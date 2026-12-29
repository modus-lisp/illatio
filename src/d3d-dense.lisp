;;;; d3d-dense.lisp -- a qwen2 / qwen3 / llama model, Q8_0 (where the kernels are Lisp Q4_0 too, and Q6_K, made Q8_0
;;;; when it is copied there) on Direct3D 11 (src/d3d/dense.hlsl), through vessel's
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
(defparameter *d3d-part-bytes* nil "The most bytes copied to the GPU at a time, where that should be less than a whole buffer.")

(defstruct (dmat (:constructor %make-dmat))
  name (rows 0 :type fixnum) (cols 0 :type fixnum)
  (bits 8)                              ; of a weight on the GPU: 8 or 4
  (chunks '()))                         ; (int8s scales first-row rows) each, in order

(defstruct (dmodel (:constructor %make-dmodel))
  (mats (make-hash-table))              ; a GMAT's offset in the file -> DMAT (a tied output is the embedding)
  (vecs (make-hash-table :test 'eq))    ; f32 vector (a norm, a bias) -> buffer
  (kernels (make-hash-table :test 'equal)))

(defvar *d3d-shader* nil "dense.hlsl, compiled once; or the same kernels in another language (dense-kernels.lisp).")
(defvar *d3d-constants* 0 "Where the kernels have their constants.")
(defvar *d3d-tokens* 8 "The tokens a column of MATMUL_Q8's groups takes.")
(defvar *d3d-rows* 16 "The rows a group of MATMUL_Q8 or MATVEC_Q8 takes.")
(defvar *d3d-tiles* nil "Are many tokens multiplied by TOKENS_Q8 and TOKENS_Q4, 16 of them a group?  Where the card can.")
(defparameter *d3d-batch* 32 "Tokens a pass takes at most in a prefill (each buffer is sized for this many).")
(defvar *d3d-narrow* 0 "Up to so many rows NARROW_Q8 multiplies a matrix instead, for one token or many.")

(defun d3d-source-path () (asdf:system-relative-pathname "illatio" "src/d3d/dense.hlsl"))

(defun d3d-shader ()
  (or *d3d-shader*
      (setf *d3d-shader*
            (let ((lisp (and (eq (kiln-gpu:gpu-language) :lisp) (find-symbol "*DENSE-KERNELS*" "ILLATIO-KERNELS"))))
              (cond (lisp (setf *d3d-constants* 1 *d3d-tokens* 1 *d3d-rows* 64 *d3d-narrow* 1024)
                          (let ((can (find-symbol "GPU-CAN" "KILN-GPU")))
                            (when (and can (funcall can :byte-products)) (setf *d3d-tiles* t *d3d-batch* 512))
                            (setf (symbol-value (find-symbol "*WHOLE-BLOCKS*" "ILLATIO-KERNELS")) (and can (funcall can :registers))))
                          (symbol-value lisp))
                    (t (kiln-gpu:gpu-shader
                        (with-open-file (s (d3d-source-path))
                          (let ((text (make-string (file-length s)))) (subseq text 0 (read-sequence text s)))))))))))

(defun d3d-kernel (dm name)
  (or (gethash name (dmodel-kernels dm))
      (setf (gethash name (dmodel-kernels dm))
            (or (kiln-gpu:gpu-compute (d3d-shader) name) (error "the kernel ~A did not compile" name)))))

;;; --- the file's bytes to the GPU ----------------------------------------------------------------------------------

;;; On Modus a matrix goes from the file to native memory by the runtime's own read(2), never through a Lisp vector;
;;; elsewhere through a byte vector: on Modus without a system under it, where a file is one of a mounted volume (and on
;;; SBCL on Windows, which has none of this, but keeps the code honest).

(defun %rt (name) (or (find-symbol name "MODUS-INT") (error "modus has no ~A" name)))

(defstruct (d3d-file (:constructor %make-d3d-file)) fd stream (buf 0) (size 0))

(defun no-system-p ()
  "Is there no system under this Modus whose calls would read a file?"
  #+modus (some (lambda (in) (let ((p (and (find-package in) (find-symbol "%CAB-NO-OS-P" in)))) (and p (fboundp p) (funcall p))))
                 '("MODUS-INT" "MODUS.RUNTIME"))
  #-modus t)

(defun d3d-open (path)
  (if (no-system-p)
      (%make-d3d-file :stream (open path :element-type '(unsigned-byte 8)))
      (let ((fd (funcall (%rt "%SYS-OPEN-RDONLY") (namestring path))))
        (when (minusp fd) (error "cannot open ~A (~D)" path fd))
        (%make-d3d-file :fd fd))))

(defun d3d-close (f)
  (cond ((d3d-file-stream f) (close (d3d-file-stream f)))
        (t (funcall (%rt "%SYS-CLOSE") (d3d-file-fd f))
           (unless (zerop (d3d-file-buf f)) (funcall (%rt "W32-FREE") (d3d-file-buf f) (d3d-file-size f))))))

(defun d3d-bytes (f offset n)
  "N bytes of the file at OFFSET as kiln-gpu data: (:address A N) where a system reads them, else a byte vector."
  (cond ((d3d-file-stream f)
         (let ((v (make-array n :element-type '(unsigned-byte 8))))
           (file-position (d3d-file-stream f) offset)
           (unless (= n (read-sequence v (d3d-file-stream f))) (error "the model file ended early (after ~D)" offset))
           v))
        (t (when (< (d3d-file-size f) n)
             (unless (zerop (d3d-file-buf f)) (funcall (%rt "W32-FREE") (d3d-file-buf f) (d3d-file-size f)))
             (setf (d3d-file-size f) n (d3d-file-buf f) (funcall (%rt "W32-ALLOC") n)))
           (funcall (%rt "%SYS-LSEEK") (d3d-file-fd f) offset 0)
           (let ((done 0))
             (loop while (< done n)
                   do (let ((got (funcall (%rt "%SYS-READ-RAW") (d3d-file-fd f) (+ (d3d-file-buf f) done)
                                          (min (- n done) (* 16 1024 1024)))))
                        (when (< got 1) (error "the model file ended early (at ~D)" (+ offset done)))
                        (incf done got))))
           (list :address (d3d-file-buf f) n))))

(defun dmat-uploads (dm f g)
  "What copies GMAT G to the GPU, a chunk of rows at a time or a part of one: functions, each answering its bytes in the file.
   The file's blocks are copied up, then split there (REPACK_Q8) into aligned int8s and float scales."
  (unless (member (gmat-type g) (if (zerop *d3d-narrow*) '(:q8_0) '(:q8_0 :q4_0 :q6_k)))
    (error "the GPU here multiplies Q8_0~:[ and Q4_0, and makes Q8_0 of Q6_K~;~]; ~A is ~A" (zerop *d3d-narrow*) (gmat-name g) (gmat-type g)))
  (let* ((bits (if (eq (gmat-type g) :q4_0) 4 8)) (repack (ecase (gmat-type g) (:q8_0 "repack_q8") (:q4_0 "repack_q4") (:q6_k "repack_q6k")))
         (rb (gmat-row-bytes g)) (rows (gmat-rows g)) (cols (gmat-cols g))
         (per (min rows (* 32 (max 1 (floor *d3d-chunk-bytes* (* 32 rb))))))
         (blocks (* 4 (ceiling cols 128)))                ; the Lisp kernels' tiles: whole ones of 32 rows by 4 blocks
         (w (%make-dmat :name (gmat-name g) :rows rows :cols cols :bits bits :chunks nil)))
    (setf (gethash (gmat-offset g) (dmodel-mats dm)) w)
    (labels ((bytes (r0 n) (d3d-bytes f (+ (gmat-offset g) (* r0 rb)) (* n rb)))
             (repack (raw r0 n)
               (let ((qs (kiln-gpu:gpu-storage (* 4 bits (ceiling n 32) 32 blocks)))
                     (d (kiln-gpu:gpu-storage (* 4 (ceiling n 32) 32 blocks)))
                     (nb (* n (floor cols 32))))
                 (unless (and raw qs d) (error "no GPU buffer for ~A" (gmat-name g)))
                 (let ((groups (ceiling nb 64)))
                   (kiln-gpu:with-gpu-compute (p)
                     (run p dm nil repack (list raw qs d) (list nb (floor cols 32))
                          (min groups 32768) (ceiling groups 32768))))
                 (kiln-gpu:gpu-free raw)
                 (setf (dmat-chunks w) (append (dmat-chunks w) (list (list qs d r0 n))))))
             (uploads (r0 n)
               (let ((part (if *d3d-part-bytes* (* 2 (max 1 (floor *d3d-part-bytes* (* 2 rb)))) n)) (raw nil))
                 (if (>= part n)
                     (list (lambda () (repack (kiln-gpu:gpu-storage (bytes r0 n)) r0 n) (* n rb)))
                     (loop for at from 0 below n by part
                           collect (let ((at at) (m (min part (- n at))))
                                     (lambda ()
                                       (unless raw (setq raw (kiln-gpu:gpu-storage (* n rb))))
                                       (kiln-gpu:gpu-write raw (bytes (+ r0 at) m) (* at rb))
                                       (when (= (+ at m) n) (repack raw r0 n))
                                       (* m rb))))))))
      (loop for r0 from 0 below rows by per append (uploads r0 (min per (- rows r0)))))))

(defun model-gmats (m)
  (remove-duplicates
   (remove nil (list* (model-token-embd m) (model-output m)
                      (loop for l across (model-layers m)
                            append (list (layer-wq l) (layer-wk l) (layer-wv l) (layer-wo l)
                                         (layer-wgate l) (layer-wup l) (layer-wdown l)))))
   :key #'gmat-offset))

(defun loading-model-d3d (path)
  "The model at PATH run by Direct3D: its metadata, tokenizer and small vectors read as usual, its matrices still to be
   copied to the GPU.  A function that copies some (*D3D-PART-BYTES*, as it is now) each time it is called and answers
   how much is there, 0 to 1, and in the end the model."
  (let ((m (let ((*matrices-in-file* t)) (load-model path :threads 1))) (dm (%make-dmodel)))
    (unless (member (model-arch m) '("qwen2" "qwen3" "llama") :test #'equal)
      (error "the Direct3D path runs qwen2, qwen3 and llama models; this is ~A" (model-arch m)))
    (d3d-shader)
    (dolist (k (list* "repack_q8" "embed_q8" "rmsnorm" "quantize_q8" "matmul_q8" "matvec_q8" "rope_store" "attention"
                      "swiglu" "add" (append (when (plusp *d3d-narrow*) '("narrow_q8" "repack_q4" "repack_q6k" "embed_q4" "matmul_q4" "matvec_q4" "narrow_q4"))
                                             (when *d3d-tiles* '("tokens_quantize" "tokens_q8" "tokens_q4")))))
      (d3d-kernel dm k))
    (flet ((vec (v) (when v
                      (or (gethash v (dmodel-vecs dm))
                          (setf (gethash v (dmodel-vecs dm)) (kiln-gpu:gpu-storage v))))))
      (vec (model-output-norm m))
      (loop for l across (model-layers m)
            do (mapc #'vec (list (layer-attn-norm l) (layer-ffn-norm l) (layer-q-norm l) (layer-k-norm l)
                                 (layer-bq l) (layer-bk l) (layer-bv l)))))
    (let* ((mats (model-gmats m)) (f (d3d-open path)) (done 0)
           (all (loop for g in mats sum (* (gmat-rows g) (gmat-row-bytes g))))
           (left (loop for g in mats append (dmat-uploads dm f g))))
      (lambda ()
        (when left
          (let ((ok nil))
            (unwind-protect (progn (incf done (funcall (pop left))) (setq ok t))
              (unless (and ok left) (d3d-close f)))))
        (cond (left (/ done (float all 1f0)))
              (t (setf (model-d3d m) dm) m))))))

(defun load-model-d3d (path)
  "The model at PATH run by Direct3D, its matrices on the GPU."
  (loop with step = (loading-model-d3d path)
        for m = (funcall step) unless (realp m) return m))

(defun dmat-of (dm g) (or (gethash (gmat-offset g) (dmodel-mats dm)) (error "~A is not on the GPU" (gmat-name g))))
(defun dvec-of (dm v) (and v (or (gethash v (dmodel-vecs dm)) (error "a vector is not on the GPU"))))

;;; --- a context's buffers ----------------------------------------------------------------------------------------


(defstruct (dctx (:constructor %make-dctx))
  x h q k v att fa fb xq xs logits scores rope kc vc
  (rope-table (make-array 0 :element-type 'single-float))
  (consts (make-array 64 :element-type '(unsigned-byte 8) :initial-element 0)))

(defun d3d-state (ctx)
  (or (getf (context-plist ctx) :d3d)
      (setf (getf (context-plist ctx) :d3d) (make-d3d-state ctx))))

(defun make-d3d-state (ctx)
  (let* ((m (context-model ctx)) (n-ctx (context-n-ctx ctx)) (b *d3d-batch*)
         (d (model-d m)) (f (model-ffn m)) (hd (model-head-dim m))
         (qd (model-q-dim m)) (kvd (* (model-n-kv-head m) hd)) (mx (* 128 (ceiling (max d qd f) 128))))
    (flet ((buf (floats) (kiln-gpu:gpu-storage (* 4 (max 4 floats)))))
      (%make-dctx :x (buf (* b d)) :h (buf (* b (max d qd))) :q (buf (* b qd)) :k (buf (* b kvd))
                  :v (buf (* b kvd)) :att (buf (* b qd)) :fa (buf (* b f)) :fb (buf (* b f))
                  :xq (kiln-gpu:gpu-storage (* b mx)) :xs (buf (* b (ceiling mx 32)))
                  :logits (buf (model-n-vocab m))
                  :scores (buf (* b (model-n-head m) n-ctx))
                  :rope (buf (* b hd))
                  :rope-table (make-array (* b hd) :element-type 'single-float)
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
    (kiln-gpu:gpu-constants pass c *d3d-constants*))
  (kiln-gpu:gpu-dispatch pass gx gy))

(defun d3d-norm (pass dm st x w out n eps &key (groups 1) (offset 0))
  (run pass dm st "rmsnorm" (list x (dvec-of dm w) out) (list n groups eps offset) groups))

(defun d3d-quantize (pass dm st x n &key (tokens 1) (offset 0))
  "N activations of X for each of TOKENS tokens, from OFFSET (a whole number of rows), to Q8_0, for D3D-MATMUL."
  (let ((blocks (floor (if (and *d3d-tiles* (> tokens 1)) n (* n tokens)) 32)))
    (when (and *d3d-tiles* (> tokens 1))
      (return-from d3d-quantize
        (run pass dm st "tokens_quantize" (list x (dctx-xq st) (dctx-xs st)) (list blocks) (ceiling blocks 64) tokens)))
    (run pass dm st "quantize_q8" (list x (dctx-xq st) (dctx-xs st)) (list blocks offset) (ceiling blocks 64))))

(defun d3d-matmul (pass dm st w y tokens &key bias add)
  "Y = W X for TOKENS tokens' activations D3D-QUANTIZE left, a row of Y each (+ BIAS, + Y's own when ADD)."
  (let* ((dw (dmat-of dm w)) (b (dvec-of dm bias)) (narrow (<= (dmat-rows dw) *d3d-narrow*)) (q4 (= (dmat-bits dw) 4)))
    (dolist (c (dmat-chunks dw))
      (destructuring-bind (qs d r0 n) c
        (if (and *d3d-tiles* (> tokens 1))
            (run pass dm st (if q4 "tokens_q4" "tokens_q8") (list qs d (dctx-xq st) (dctx-xs st) y b)
                 (list n (floor (dmat-cols dw) 32) (logior (if b 1 0) (if add 2 0)) r0 (dmat-rows dw) tokens)
                 (ceiling tokens 16) (ceiling n 32))
        (if (and (= tokens 1) (not narrow))
            (let ((groups (ceiling n *d3d-rows*)))
              (run pass dm st (if q4 "matvec_q4" "matvec_q8") (list qs d (dctx-xq st) (dctx-xs st) y b)
                   (list n (floor (dmat-cols dw) 32) (logior (if b 1 0) (if add 2 0)) r0)
                   (min groups 32768) (ceiling groups 32768)))
            (run pass dm st (if narrow (if q4 "narrow_q4" "narrow_q8") (if q4 "matmul_q4" "matmul_q8")) (list qs d (dctx-xq st) (dctx-xs st) y b)
                 (list n (floor (dmat-cols dw) 32) (logior (if b 1 0) (if add 2 0)) r0 (dmat-rows dw) tokens)
                 (ceiling n *d3d-rows*) (ceiling tokens *d3d-tokens*))))))))

(defun d3d-embed (pass dm st w token offset)
  (let ((dw (dmat-of dm w)))
    (destructuring-bind (qs d r0 n) (find-if (lambda (c) (< token (+ (third c) (fourth c)))) (dmat-chunks dw))
      (declare (ignore n))
      (run pass dm st (if (= (dmat-bits dw) 4) "embed_q4" "embed_q8") (list qs d (dctx-x st)) (list (- token r0) (dmat-cols dw) offset)
           (ceiling (dmat-cols dw) 64)))))

;;; --- a pass: a token, or a chunk of a prompt ----------------------------------------------------------------------

(defvar *d3d-starts* '(3 9) "The layers before which what a token's pass has so far is submitted.")

(defun d3d-start (ctx tokens logits)
  "TOKENS (at most *D3D-BATCH*) at the next positions, in one compute pass, the last one's logits made when LOGITS: the
   buffer they will be in.  A token's arithmetic is the same however many share its pass."
  (let* ((m (context-model ctx)) (dm (model-d3d m)) (st (d3d-state ctx))
         (pos (context-pos ctx)) (nt (length tokens)) (eps (model-eps m))
         (d (model-d m)) (f (model-ffn m)) (hd (model-head-dim m))
         (nh (model-n-head m)) (nkv (model-n-kv-head m)) (qd (model-q-dim m)))
    (assert (<= 1 nt *d3d-batch*))
    (when (> (+ pos nt) (context-n-ctx ctx))
      (error "context is full (~D tokens)" (context-n-ctx ctx)))
    (let ((tab (dctx-rope-table st)) (half (floor hd 2)))
      (dotimes (j nt)
        (multiple-value-bind (cos sin) (rope-table hd (+ pos j) (model-rope-base m))
          (replace tab cos :start1 (* j hd)) (replace tab sin :start1 (+ (* j hd) half))))
      (kiln-gpu:gpu-write (dctx-rope st) (if (= nt *d3d-batch*) tab (subseq tab 0 (* nt hd)))))
    (kiln-gpu:with-gpu-compute (p)
      (loop for tok in tokens for j from 0 do (d3d-embed p dm st (model-token-embd m) tok (* j d)))
      (loop for li below (model-n-layer m)
            for l = (svref (model-layers m) li)
            do (when (and (= nt 1) (member li *d3d-starts*)) ; a token's first layers run while the others are recorded
                 (kiln-gpu:gpu-compute-end p) (setq p (kiln-gpu:gpu-compute-begin)))
               (d3d-norm p dm st (dctx-x st) (layer-attn-norm l) (dctx-h st) d eps :groups nt)
               (d3d-quantize p dm st (dctx-h st) d :tokens nt)
               (d3d-matmul p dm st (layer-wq l) (dctx-q st) nt :bias (layer-bq l))
               (d3d-matmul p dm st (layer-wk l) (dctx-k st) nt :bias (layer-bk l))
               (d3d-matmul p dm st (layer-wv l) (dctx-v st) nt :bias (layer-bv l))
               (when (layer-q-norm l)
                 (d3d-norm p dm st (dctx-q st) (layer-q-norm l) (dctx-q st) hd eps :groups (* nt nh)))
               (when (layer-k-norm l)
                 (d3d-norm p dm st (dctx-k st) (layer-k-norm l) (dctx-k st) hd eps :groups (* nt nkv)))
               (run p dm st "rope_store"
                    (list (dctx-q st) (dctx-k st) (dctx-v st) (svref (dctx-kc st) li) (svref (dctx-vc st) li)
                          (dctx-rope st))
                    (list hd nh nkv pos (if (model-rope-neox m) 1 0))
                    (+ nh nkv) nt)
               (run p dm st "attention"
                    (list (dctx-q st) (svref (dctx-kc st) li) (svref (dctx-vc st) li) (dctx-att st) (dctx-scores st))
                    (list hd (floor nh nkv) nkv (1+ pos) (context-n-ctx ctx) (/ 1f0 (sqrt (float hd 1f0))))
                    nh nt)
               (d3d-quantize p dm st (dctx-att st) qd :tokens nt)
               (d3d-matmul p dm st (layer-wo l) (dctx-x st) nt :add t)
               (d3d-norm p dm st (dctx-x st) (layer-ffn-norm l) (dctx-h st) d eps :groups nt)
               (d3d-quantize p dm st (dctx-h st) d :tokens nt)
               (d3d-matmul p dm st (layer-wgate l) (dctx-fa st) nt)
               (d3d-matmul p dm st (layer-wup l) (dctx-fb st) nt)
               (run p dm st "swiglu" (list (dctx-fa st) (dctx-fb st)) (list (* nt f)) (ceiling (* nt f) 64))
               (d3d-quantize p dm st (dctx-fa st) f :tokens nt)
               (d3d-matmul p dm st (layer-wdown l) (dctx-x st) nt :add t))
      (when logits                                     ; the last token's only
        (d3d-norm p dm st (dctx-x st) (model-output-norm m) (dctx-h st) d eps :offset (* (1- nt) d))
        (d3d-quantize p dm st (dctx-h st) d :offset (* (1- nt) d))
        (d3d-matmul p dm st (model-output m) (dctx-logits st) 1)))
    (incf (context-pos ctx) nt)
    (dctx-logits st)))

(defun d3d-pass (ctx tokens logits)
  "D3D-START's work done, the logits read back into the context when LOGITS."
  (let ((out (d3d-start ctx tokens logits)))
    (when logits (kiln-gpu:gpu-read out (context-logits ctx)))
    ctx))

(defun d3d-forward (ctx token logits) (d3d-pass ctx (list token) logits))

(defun d3d-eval (ctx tokens)
  "Feed TOKENS, *D3D-BATCH* a pass; only the last one's logits are read."
  (loop for rest = tokens then (nthcdr *d3d-batch* rest)
        while rest
        do (d3d-pass ctx (subseq rest 0 (min *d3d-batch* (length rest))) (null (nthcdr *d3d-batch* rest))))
  ctx)
