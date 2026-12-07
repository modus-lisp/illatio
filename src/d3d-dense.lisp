;;;; d3d-dense.lisp -- a qwen2 / qwen3 / llama model, Q8_0, on Direct3D 11 (src/d3d/dense.hlsl), through vessel's
;;;; kiln-gpu compute passes.
;;;
;;; Loaded after vessel's gpu.lisp (it needs the KILN-GPU package), so it is a system of its own, illatio/d3d, that
;;; nothing else depends on.  The matrices are left in the file when the model loads (GMATs, as for Metal and CUDA)
;;; and go to the GPU once, as the file has them -- Q8_0's 34-byte blocks -- to be split there into aligned int8s and
;;; float scales (REPACK_Q8).  Direct3D 11 caps a buffer (128 MB on a small device), so a matrix is held in chunks of
;;; whole rows, *D3D-CHUNK-BYTES* at most; a product runs a dispatch a chunk.  A token is one compute pass -- the
;;; embedding, every layer, the output -- and the CPU reads back only the logits.
;;;
;;; The arithmetic is the CPU path's (model.lisp): activations quantized to Q8_0 as ggml does, RMS norms, RoPE from
;;; ROPE-TABLE's own cos and sin, softmax with exp in floats.  The sums the CPU takes in double are floats here.
;;;
;;;   (load-model-d3d path)        the model, its matrices on the GPU; then GENERATE etc. as for any model

(in-package #:illatio)

(defparameter *d3d-chunk-bytes* (* 64 1024 1024) "The most bytes of a matrix one GPU buffer holds.")

(defstruct (dmat (:constructor %make-dmat))
  name (rows 0 :type fixnum) (cols 0 :type fixnum)
  (chunks '()))                         ; (int8s scales first-row rows) each, in order

(defstruct (dmodel (:constructor %make-dmodel))
  (mats (make-hash-table))              ; a GMAT's offset in the file -> DMAT (a tied output is the embedding)
  (vecs (make-hash-table :test 'eq))    ; f32 vector (a norm, a bias) -> buffer
  (kernels (make-hash-table :test 'equal)))

(defvar *d3d-shader* nil "dense.hlsl, compiled once.")

(defun d3d-source-path () (asdf:system-relative-pathname "illatio" "src/d3d/dense.hlsl"))

(defun d3d-kernel (dm name)
  (or (gethash name (dmodel-kernels dm))
      (setf (gethash name (dmodel-kernels dm))
            (or (kiln-gpu:gpu-compute
                 (or *d3d-shader*
                     (setf *d3d-shader*
                           (kiln-gpu:gpu-shader
                            (with-open-file (s (d3d-source-path))
                              (let ((text (make-string (file-length s))))
                                (subseq text 0 (read-sequence text s)))))))
                 name)
                (error "dense.hlsl's ~A did not compile" name)))))

;;; --- the file's bytes to the GPU ----------------------------------------------------------------------------------

;;; On Modus a matrix goes from the file to native memory by the runtime's own read(2), never through a Lisp vector;
;;; elsewhere through a byte vector (SBCL on Windows has none of this, but keeps the code honest).

(defun %rt (name) (or (find-symbol name "MODUS-INT") (error "modus has no ~A" name)))

(defstruct (d3d-file (:constructor %make-d3d-file)) fd stream (buf 0) (size 0))

(defun d3d-open (path)
  #+modus (let ((fd (funcall (%rt "%SYS-OPEN-RDONLY") (namestring path))))
            (when (minusp fd) (error "cannot open ~A (~D)" path fd))
            (%make-d3d-file :fd fd))
  #-modus (%make-d3d-file :stream (open path :element-type '(unsigned-byte 8))))

(defun d3d-close (f)
  #+modus (progn (funcall (%rt "%SYS-CLOSE") (d3d-file-fd f))
                 (unless (zerop (d3d-file-buf f)) (funcall (%rt "W32-FREE") (d3d-file-buf f) (d3d-file-size f))))
  #-modus (close (d3d-file-stream f)))

(defun d3d-bytes (f offset n)
  "N bytes of the file at OFFSET as kiln-gpu data: (:address A N) on Modus, else a byte vector."
  #+modus
  (progn
    (when (< (d3d-file-size f) n)
      (unless (zerop (d3d-file-buf f)) (funcall (%rt "W32-FREE") (d3d-file-buf f) (d3d-file-size f)))
      (setf (d3d-file-size f) n (d3d-file-buf f) (funcall (%rt "W32-ALLOC") n)))
    (funcall (%rt "%SYS-LSEEK") (d3d-file-fd f) offset 0)
    (let ((done 0))
      (loop while (< done n)
            do (let ((got (funcall (%rt "%SYS-READ-RAW") (d3d-file-fd f) (+ (d3d-file-buf f) done)
                                   (min (- n done) (* 16 1024 1024)))))
                 (when (< got 1) (error "the model file ended early (at ~D)" (+ offset done)))
                 (incf done got))))
    (list :address (d3d-file-buf f) n))
  #-modus
  (let ((v (make-array n :element-type '(unsigned-byte 8))))
    (file-position (d3d-file-stream f) offset)
    (read-sequence v (d3d-file-stream f))
    v))

(defun upload-dmat (dm f g)
  "GMAT G to the GPU, a chunk of rows at a time: the file's blocks copied up, then split there (REPACK_Q8) into
   aligned int8s and float scales."
  (unless (eq (gmat-type g) :q8_0)
    (error "the Direct3D path multiplies Q8_0; ~A is ~A" (gmat-name g) (gmat-type g)))
  (let* ((rb (gmat-row-bytes g)) (rows (gmat-rows g)) (cols (gmat-cols g))
         (per (max 1 (min rows (floor *d3d-chunk-bytes* rb)))))
    (%make-dmat :name (gmat-name g) :rows rows :cols cols
                :chunks (loop for r0 from 0 below rows by per
                              for n = (min per (- rows r0))
                              for nb = (* n (floor cols 32))
                              collect (let ((raw (kiln-gpu:gpu-storage (d3d-bytes f (+ (gmat-offset g) (* r0 rb))
                                                                                  (* n rb))))
                                            (qs (kiln-gpu:gpu-storage (* n cols)))
                                            (d (kiln-gpu:gpu-storage (* 4 nb))))
                                        (unless (and raw qs d) (error "no GPU buffer for ~A" (gmat-name g)))
                                        (let ((groups (ceiling nb 64)))
                                          (kiln-gpu:with-gpu-compute (p)
                                            (run p dm nil "repack_q8" (list raw qs d) (list nb)
                                                 (min groups 32768) (ceiling groups 32768))))
                                        (kiln-gpu:gpu-free raw)
                                        (list qs d r0 n))))))

(defun model-gmats (m)
  (remove-duplicates
   (remove nil (list* (model-token-embd m) (model-output m)
                      (loop for l across (model-layers m)
                            append (list (layer-wq l) (layer-wk l) (layer-wv l) (layer-wo l)
                                         (layer-wgate l) (layer-wup l) (layer-wdown l)))))
   :key #'gmat-offset))

(defun load-model-d3d (path)
  "The model at PATH run by Direct3D: its metadata, tokenizer and small vectors read as usual, its matrices copied
   to the GPU."
  (let ((m (let ((*matrices-in-file* t)) (load-model path :threads 1))))
    (unless (member (model-arch m) '("qwen2" "qwen3" "llama") :test #'equal)
      (error "the Direct3D path runs qwen2, qwen3 and llama models; this is ~A" (model-arch m)))
    (let ((dm (%make-dmodel)) (f (d3d-open path)))
      (dolist (k '("repack_q8" "embed_q8" "rmsnorm" "quantize_q8" "matvec_q8" "rope_store" "attn_decode" "swiglu"
                   "add"))
        (d3d-kernel dm k))
      (unwind-protect
           (dolist (g (model-gmats m))
             (setf (gethash (gmat-offset g) (dmodel-mats dm)) (upload-dmat dm f g)))
        (d3d-close f))
      (flet ((vec (v) (when v
                        (or (gethash v (dmodel-vecs dm))
                            (setf (gethash v (dmodel-vecs dm)) (kiln-gpu:gpu-storage v))))))
        (vec (model-output-norm m))
        (loop for l across (model-layers m)
              do (mapc #'vec (list (layer-attn-norm l) (layer-ffn-norm l) (layer-q-norm l) (layer-k-norm l)
                                   (layer-bq l) (layer-bk l) (layer-bv l)))))
      (setf (model-d3d m) dm)
      m)))

(defun dmat-of (dm g) (or (gethash (gmat-offset g) (dmodel-mats dm)) (error "~A is not on the GPU" (gmat-name g))))
(defun dvec-of (dm v) (and v (or (gethash v (dmodel-vecs dm)) (error "a vector is not on the GPU"))))

;;; --- a context's buffers ----------------------------------------------------------------------------------------

(defstruct (dctx (:constructor %make-dctx))
  x h q k v att fa fb xq xs logits scores rope kc vc
  (consts (make-array 64 :element-type '(unsigned-byte 8) :initial-element 0)))

(defun d3d-state (ctx)
  (or (getf (context-plist ctx) :d3d)
      (setf (getf (context-plist ctx) :d3d) (make-d3d-state ctx))))

(defun make-d3d-state (ctx)
  (let* ((m (context-model ctx)) (n-ctx (context-n-ctx ctx))
         (d (model-d m)) (f (model-ffn m)) (hd (model-head-dim m))
         (qd (model-q-dim m)) (kvd (* (model-n-kv-head m) hd)) (mx (max d qd f)))
    (flet ((buf (floats) (kiln-gpu:gpu-storage (* 4 (max 4 floats)))))
      (%make-dctx :x (buf d) :h (buf (max d qd)) :q (buf qd) :k (buf kvd) :v (buf kvd) :att (buf qd)
                  :fa (buf f) :fb (buf f)
                  :xq (kiln-gpu:gpu-storage mx) :xs (buf (ceiling mx 32))
                  :logits (buf (model-n-vocab m))
                  :scores (buf (* (model-n-head m) n-ctx))
                  :rope (buf hd)
                  :kc (coerce (loop repeat (model-n-layer m) collect (buf (* n-ctx kvd))) 'simple-vector)
                  :vc (coerce (loop repeat (model-n-layer m) collect (buf (* n-ctx kvd))) 'simple-vector)))))

(defun free-d3d-state (ctx)
  (let ((st (getf (context-plist ctx) :d3d)))
    (when st
      (dolist (b (list (dctx-x st) (dctx-h st) (dctx-q st) (dctx-k st) (dctx-v st) (dctx-att st) (dctx-fa st)
                       (dctx-fb st) (dctx-xq st) (dctx-xs st) (dctx-logits st) (dctx-scores st) (dctx-rope st)))
        (kiln-gpu:gpu-free b))
      (map nil #'kiln-gpu:gpu-free (dctx-kc st))
      (map nil #'kiln-gpu:gpu-free (dctx-vc st))
      (remf (context-plist ctx) :d3d))))

;;; --- a dispatch -------------------------------------------------------------------------------------------------

(defun %u32 (x) (if (floatp x) (single-bits (float x 1f0)) (ldb (byte 32 0) x)))

(defvar *d3d-consts* (make-array 64 :element-type '(unsigned-byte 8) :initial-element 0))

(defun run (pass dm st kernel buffers constants gx &optional (gy 1))
  "KERNEL over GX x GY groups, BUFFERS at u0, u1, ... (NIL leaves a slot), CONSTANTS (integers, floats) in c0..c3.
   ST, a context's state, or NIL."
  (kiln-gpu:gpu-use pass (d3d-kernel dm kernel))
  (loop for b in buffers for i from 0 when b do (kiln-gpu:gpu-bind pass b i))
  (let ((c (if st (dctx-consts st) *d3d-consts*)))
    (fill c 0)
    (loop for x in constants for o from 0 by 4
          do (let ((w (%u32 x)))
               (setf (aref c o) (ldb (byte 8 0) w) (aref c (+ o 1)) (ldb (byte 8 8) w)
                     (aref c (+ o 2)) (ldb (byte 8 16) w) (aref c (+ o 3)) (ldb (byte 8 24) w))))
    (kiln-gpu:gpu-constants pass c 0))
  (kiln-gpu:gpu-dispatch pass gx gy))

(defun d3d-norm (pass dm st x w out n eps &key (groups 1) (offset 0))
  (run pass dm st "rmsnorm" (list x (dvec-of dm w) out) (list n groups eps offset) groups))

(defun d3d-quantize (pass dm st x n)
  (run pass dm st "quantize_q8" (list x (dctx-xq st) (dctx-xs st)) (list (floor n 32)) (ceiling (floor n 32) 64)))

(defun d3d-matvec (pass dm st w y &key bias add)
  "Y = W x, x the activations D3D-QUANTIZE left (+ BIAS, + Y's own when ADD)."
  (let ((dw (dmat-of dm w)) (b (dvec-of dm bias)))
    (dolist (c (dmat-chunks dw))
      (destructuring-bind (qs d r0 n) c
        (let ((groups (ceiling n 16)))
          (run pass dm st "matvec_q8" (list qs d (dctx-xq st) (dctx-xs st) y b)
               (list n (floor (dmat-cols dw) 32) (logior (if b 1 0) (if add 2 0)) r0)
               (min groups 32768) (ceiling groups 32768)))))))

(defun d3d-embed (pass dm st w token)
  (let ((dw (dmat-of dm w)))
    (destructuring-bind (qs d r0 n) (find-if (lambda (c) (< token (+ (third c) (fourth c)))) (dmat-chunks dw))
      (declare (ignore n))
      (run pass dm st "embed_q8" (list qs d (dctx-x st)) (list (- token r0) (dmat-cols dw))
           (ceiling (dmat-cols dw) 64)))))

;;; --- a token ----------------------------------------------------------------------------------------------------

(defun d3d-forward (ctx token logits)
  (let* ((m (context-model ctx)) (dm (model-d3d m)) (st (d3d-state ctx))
         (pos (context-pos ctx)) (eps (model-eps m))
         (d (model-d m)) (f (model-ffn m)) (hd (model-head-dim m))
         (nh (model-n-head m)) (nkv (model-n-kv-head m)) (qd (model-q-dim m)))
    (when (>= pos (context-n-ctx ctx))
      (error "context is full (~D tokens)" (context-n-ctx ctx)))
    (multiple-value-bind (cos sin) (rope-table hd pos (model-rope-base m))
      (let ((tab (make-array hd :element-type 'single-float)))
        (replace tab cos) (replace tab sin :start1 (floor hd 2))
        (kiln-gpu:gpu-write (dctx-rope st) tab)))
    (kiln-gpu:with-gpu-compute (p)
      (d3d-embed p dm st (model-token-embd m) token)
      (loop for li below (model-n-layer m)
            for l = (svref (model-layers m) li)
            do (d3d-norm p dm st (dctx-x st) (layer-attn-norm l) (dctx-h st) d eps)
               (d3d-quantize p dm st (dctx-h st) d)
               (d3d-matvec p dm st (layer-wq l) (dctx-q st) :bias (layer-bq l))
               (d3d-matvec p dm st (layer-wk l) (dctx-k st) :bias (layer-bk l))
               (d3d-matvec p dm st (layer-wv l) (dctx-v st) :bias (layer-bv l))
               (when (layer-q-norm l) (d3d-norm p dm st (dctx-q st) (layer-q-norm l) (dctx-q st) hd eps :groups nh))
               (when (layer-k-norm l) (d3d-norm p dm st (dctx-k st) (layer-k-norm l) (dctx-k st) hd eps :groups nkv))
               (run p dm st "rope_store"
                    (list (dctx-q st) (dctx-k st) (dctx-v st) (svref (dctx-kc st) li) (svref (dctx-vc st) li)
                          (dctx-rope st))
                    (list hd nh nkv pos (if (model-rope-neox m) 1 0))
                    (+ nh nkv))
               (run p dm st "attn_decode"
                    (list (dctx-q st) (svref (dctx-kc st) li) (svref (dctx-vc st) li) (dctx-att st) (dctx-scores st))
                    (list hd (floor nh nkv) nkv (1+ pos) (context-n-ctx ctx) (/ 1f0 (sqrt (float hd 1f0))))
                    nh)
               (d3d-quantize p dm st (dctx-att st) qd)
               (d3d-matvec p dm st (layer-wo l) (dctx-x st) :add t)
               (d3d-norm p dm st (dctx-x st) (layer-ffn-norm l) (dctx-h st) d eps)
               (d3d-quantize p dm st (dctx-h st) d)
               (d3d-matvec p dm st (layer-wgate l) (dctx-fa st))
               (d3d-matvec p dm st (layer-wup l) (dctx-fb st))
               (run p dm st "swiglu" (list (dctx-fa st) (dctx-fb st)) (list f) (ceiling f 64))
               (d3d-quantize p dm st (dctx-fa st) f)
               (d3d-matvec p dm st (layer-wdown l) (dctx-x st) :add t))
      (when logits
        (d3d-norm p dm st (dctx-x st) (model-output-norm m) (dctx-h st) d eps)
        (d3d-quantize p dm st (dctx-h st) d)
        (d3d-matvec p dm st (model-output m) (dctx-logits st))))
    (incf (context-pos ctx))
    (when logits (kiln-gpu:gpu-read (dctx-logits st) (context-logits ctx)))
    ctx))

(defun d3d-eval (ctx tokens)
  "Feed TOKENS a token a pass; only the last one's logits are read."
  (loop for (tok . more) on tokens do (d3d-forward ctx tok (null more)))
  ctx)
