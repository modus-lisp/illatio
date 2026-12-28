;;;; model.lisp — the qwen2 / llama decoder, one token at a time.
;;;
;;; Each step mirrors one ggml op of llama.cpp's graph for the architecture,
;;; in the same order and the same precision, because greedy decoding only
;;; agrees with llama.cpp for as long as the logits do:
;;;
;;;   x = embd[token]
;;;   per layer:  h = rmsnorm(x)·attn_norm
;;;               q,k,v = Wq h + bq, Wk h + bk, Wv h + bv   (biases: qwen2 only)
;;;               rope(q), rope(k)                            (NEOX pairing for qwen2)
;;;               x += Wo · attention(q, K[0..pos], V[0..pos])
;;;               h = rmsnorm(x)·ffn_norm
;;;               x += Wdown · (silu(Wgate h) * Wup h)
;;;   logits = Wout · rmsnorm(x)·output_norm

(in-package #:illatio)

(defstruct layer
  attn-norm wq wk wv wo bq bk bv
  q-norm k-norm                         ; qwen3: per-head RMSNorm of q and k
  ffn-norm wgate wup wdown
  ;; qwen35 (qwen35.lisp): a layer is :FULL (gated attention) or :LINEAR
  ;; (gated delta net), and its FFN is normed by post_attention_norm
  (kind :full)
  wqkv wz walpha wbeta ssm-a ssm-dt conv1d ssm-norm ssm-out
  ;; qwen35moe's FFN: router, routed experts, the shared expert and its gate
  router gexps uexps dexps shgate shup shdown shinp)

(defstruct (model (:constructor %make-model))
  gguf vocab arch name
  (n-layer 0 :type fixnum)
  (d 0 :type fixnum)             ; embedding width
  (n-head 0 :type fixnum)
  (n-kv-head 0 :type fixnum)
  (head-dim 0 :type fixnum)
  (q-dim 0 :type fixnum)         ; n-head * head-dim: d, except where a model
                                 ; declares a wider head (qwen3: 32 x 128 > 2560)
  (ffn 0 :type fixnum)
  (n-vocab 0 :type fixnum)
  (context-length 0 :type fixnum)
  (eps 1f-6 :type single-float)
  (rope-base 10000f0 :type single-float)
  (rope-neox nil)
  (act-kinds '(:q8))             ; the activation formats its matrices take
  (rope-dims 0 :type fixnum)     ; dimensions RoPE rotates (qwen35: 64 of 256)
  ;; qwen35's linear-attention shape (rows of ssm.*): the conv kernel, K
  ;; heads x their dim, V heads x their dim
  (ssm-conv 0 :type fixnum) (ssm-k-heads 0 :type fixnum) (ssm-k-dim 0 :type fixnum)
  (ssm-v-heads 0 :type fixnum) (ssm-v-dim 0 :type fixnum)
  ;; qwen35moe: experts in all, chosen a token (FFN is then an expert's width)
  (n-expert 0 :type fixnum) (n-expert-used 0 :type fixnum)
  token-embd output-norm output
  (layers #() :type simple-vector)
  pool
  gpu                                   ; a GMODEL when the GPU runs it (metal-qwen35.lisp)
  cuda                                  ; a CMODEL when an NVIDIA GPU runs it (cuda-dense.lisp)
  d3d                                   ; a DMODEL when Direct3D runs it (d3d-dense.lisp, system illatio/d3d)
  impl                                  ; a DS4F when the model is DeepSeek V4 Flash (ds4f.lisp)
  (notes '()))                          ; a plist: things said once (warnings)

(defun arch-key (g arch key) (meta g (format nil "~A.~A" arch key)))

(defun load-model (path &key (threads (default-thread-count)))
  "Read the GGUF model at PATH: weights, tokenizer, and a pool of THREADS."
  (when (funcall 'inkling2-path-p path)        ; Inkling 2 ships as safetensors, not GGUF
    (return-from load-model (funcall 'load-inkling2-model path threads)))
  (let ((arch (meta (read-gguf path) "general.architecture")))
    (cond ((equal arch "deepseek4") (load-ds4f-model path threads))
          ((equal arch "deepseek41") (load-ds41f-model path threads))
          ((equal arch "glm5-next") (load-g53-model path threads))
          (t (finish-model (load-model-1 path threads))))))

(defun load-model-1 (path threads)
  (let* ((g (read-gguf path))
         (arch (meta g "general.architecture"))
         (n-layer (arch-key g arch "block_count"))
         (d (arch-key g arch "embedding_length"))
         (n-head (arch-key g arch "attention.head_count"))
         (vocab (make-vocab-from-gguf g)))
    ;; qwen3vl: Qwen3-VL's text model is qwen3's.  Its M-RoPE turns a token's
    ;; frequencies by three positions, which for text are one and the same:
    ;; NEOX RoPE.  (Pictures, which would need the others, are not read.)
    (unless (member arch '("qwen2" "qwen3" "qwen3vl" "qwen35" "qwen35moe" "llama") :test #'equal)
      (error "architecture ~S is not supported (qwen2, qwen3, qwen3vl's text, qwen35, qwen35moe and llama are)" arch))
    (when (and (equal arch "qwen35moe") (not *matrices-in-file*))
      (error "~A: Qwen3.5 MoE (qwen35moe) runs on the GPU only so far (--gpu)" (file-namestring path)))
    (flet ((q8 (name) (load-qmat g name))
           (f32 (name) (load-f32 g name))
           (opt (name f) (and (gguf-tensor g name nil) (funcall f name))))
      (%make-model
       :gguf g :vocab vocab :arch arch :name (meta g "general.name" arch)
       :n-layer n-layer :d d :n-head n-head
       :n-kv-head (arch-key g arch "attention.head_count_kv")
       ;; attention.key_length when the model has one (qwen3's heads are 128
       ;; wide on a 2560 embedding), else the embedding split evenly
       :head-dim (or (arch-key g arch "attention.key_length") (floor d n-head))
       :q-dim (* n-head (or (arch-key g arch "attention.key_length") (floor d n-head)))
       :ffn (or (arch-key g arch "feed_forward_length") (arch-key g arch "expert_feed_forward_length"))
       :n-expert (or (arch-key g arch "expert_count") 0)
       :n-expert-used (or (arch-key g arch "expert_used_count") 0)
       :n-vocab (length (vocab-pieces vocab))
       :context-length (arch-key g arch "context_length")
       :eps (coerce (arch-key g arch "attention.layer_norm_rms_epsilon") 'single-float)
       :rope-base (coerce (or (arch-key g arch "rope.freq_base") 10000) 'single-float)
       ;; llama.cpp's rope type per architecture: qwen2 rotates (i, i+d/2)
       ;; pairs (NEOX), llama rotates adjacent (2i, 2i+1) pairs.
       :rope-neox (member arch '("qwen2" "qwen3" "qwen3vl" "qwen35" "qwen35moe") :test #'equal)
       :rope-dims (or (arch-key g arch "rope.dimension_count")
                      (arch-key g arch "attention.key_length") (floor d n-head))
       :ssm-conv (or (arch-key g arch "ssm.conv_kernel") 0)
       :ssm-k-heads (or (arch-key g arch "ssm.group_count") 0)
       :ssm-k-dim (or (arch-key g arch "ssm.state_size") 0)
       :ssm-v-heads (or (arch-key g arch "ssm.time_step_rank") 0)
       :ssm-v-dim (let ((r (arch-key g arch "ssm.time_step_rank")))
                    (if r (floor (arch-key g arch "ssm.inner_size") r) 0))
       :token-embd (q8 "token_embd.weight")
       :output-norm (f32 "output_norm.weight")
       ;; Without an output matrix the head is tied to the embedding (the
       ;; same object: SET-MODEL-ACT-KINDS below fills it in)
       :output (opt "output.weight" #'q8)
       :layers (coerce
                (loop for i below n-layer
                      collect (flet ((n (s) (format nil "blk.~D.~A" i s)))
                                (make-layer
                                 :attn-norm (f32 (n "attn_norm.weight"))
                                 ;; qwen35's linear layers have no attn_q: their
                                 ;; projections are below
                                 :kind (if (gguf-tensor g (n "attn_q.weight") nil) :full :linear)
                                 :wq (opt (n "attn_q.weight") #'q8) :wk (opt (n "attn_k.weight") #'q8)
                                 :wv (opt (n "attn_v.weight") #'q8) :wo (opt (n "attn_output.weight") #'q8)
                                 :wqkv (opt (n "attn_qkv.weight") #'q8) :wz (opt (n "attn_gate.weight") #'q8)
                                 :walpha (opt (n "ssm_alpha.weight") #'q8) :wbeta (opt (n "ssm_beta.weight") #'q8)
                                 :ssm-a (opt (n "ssm_a") #'f32) :ssm-dt (opt (n "ssm_dt.bias") #'f32)
                                 :conv1d (opt (n "ssm_conv1d.weight") #'f32)
                                 :ssm-norm (opt (n "ssm_norm.weight") #'f32)
                                 :ssm-out (opt (n "ssm_out.weight") #'q8)
                                 :bq (opt (n "attn_q.bias") #'f32)
                                 :bk (opt (n "attn_k.bias") #'f32)
                                 :bv (opt (n "attn_v.bias") #'f32)
                                 :q-norm (opt (n "attn_q_norm.weight") #'f32)
                                 :k-norm (opt (n "attn_k_norm.weight") #'f32)
                                 :ffn-norm (or (opt (n "ffn_norm.weight") #'f32)
                                               (f32 (n "post_attention_norm.weight")))
                                 :wgate (opt (n "ffn_gate.weight") #'q8)
                                 :wup (opt (n "ffn_up.weight") #'q8)
                                 :wdown (opt (n "ffn_down.weight") #'q8)
                                 ;; qwen35moe: the router, the routed experts (one matrix
                                 ;; each, the experts' rows one after another), the shared one
                                 :router (opt (n "ffn_gate_inp.weight") #'q8)
                                 :gexps (opt (n "ffn_gate_exps.weight") #'q8)
                                 :uexps (opt (n "ffn_up_exps.weight") #'q8)
                                 :dexps (opt (n "ffn_down_exps.weight") #'q8)
                                 :shgate (opt (n "ffn_gate_shexp.weight") #'q8)
                                 :shup (opt (n "ffn_up_shexp.weight") #'q8)
                                 :shdown (opt (n "ffn_down_shexp.weight") #'q8)
                                 :shinp (opt (n "ffn_gate_inp_shexp.weight") #'f32))))
                'simple-vector)
       :pool (make-pool threads)))))

(defun finish-model (m)
  "Tie the head to the embedding when the file has no output matrix, and
   note which activation formats the matrices take."
  (unless (model-output m) (setf (model-output m) (model-token-embd m)))
  (setf (model-act-kinds m)
        (remove-duplicates
         (mapcar #'matrix-act-kind
                 (list* (model-output m)
                        (loop for l across (model-layers m)
                              append (remove nil
                                             (list (layer-wq l) (layer-wk l) (layer-wv l) (layer-wo l)
                                                   (layer-wqkv l) (layer-wz l) (layer-walpha l) (layer-wbeta l)
                                                   (layer-ssm-out l)
                                                   (layer-wgate l) (layer-wup l) (layer-wdown l))))))))
  m)

;;; --- per-sequence state -----------------------------------------------------

(defstruct (context (:constructor %make-context))
  model
  (pos 0 :type fixnum)                 ; tokens in the cache
  (n-ctx 0 :type fixnum)
  (plist (list :tokens (list)))        ; :tokens -- what the cache holds
  k-cache v-cache                      ; per layer: f32 [n-ctx * kv-dim]
  ;; scratch, allocated once
  x h q k v att ffn-a ffn-b xq hq logits)

(defun make-context (model &key (n-ctx (min 4096 (model-context-length model))))
  (let* ((d (model-d model))
         (qd (model-q-dim model))
         (kv (* (model-n-kv-head model) (model-head-dim model)))
         (f (model-ffn model)))
    (prepare-context
     (own-context-caches
     (%make-context
     :model model :n-ctx n-ctx
     ;; static on modus: a 4B model's cache at 4096 tokens is 1.2 GB, more
     ;; than its copying heap's semispace; FREE-CONTEXT gives it back
     :k-cache (coerce (loop for l across (model-layers model)
                            collect (f32vec (if (and (eq (layer-kind l) :full) (not (model-d3d model))) (* n-ctx kv) 0) :static t))
                      'simple-vector)
     :v-cache (coerce (loop for l across (model-layers model)
                            collect (f32vec (if (and (eq (layer-kind l) :full) (not (model-d3d model))) (* n-ctx kv) 0) :static t))
                      'simple-vector)
     :x (f32vec d) :h (f32vec d) :q (f32vec qd) :k (f32vec kv) :v (f32vec kv)
     :att (f32vec qd) :ffn-a (f32vec f) :ffn-b (f32vec f)
     :xq (make-qact (max d qd) (model-act-kinds model)) :hq (make-qact f (model-act-kinds model))
     :logits (f32vec (model-n-vocab model)))))))

(defun prepare-context (ctx)
  "Whatever a context's device needs made before it runs (its CUDA buffers)."
  #+(and sbcl linux) (when (model-cuda (context-model ctx)) (cuda-state ctx))
  ctx)

(defun context-static-vectors (ctx)
  "The vectors of CTX outside the heap: its KV cache and recurrent state."
  (let ((st (getf (context-plist ctx) :q35)))
    (concatenate 'list (context-k-cache ctx) (context-v-cache ctx) (and st (q35-ssm st)))))

(defun own-context-caches (ctx)
  "Have CTX's caches freed with it, if FREE-CONTEXT doesn't free them first."
  (disown-static-vectors ctx)
  (own-static-vectors ctx (context-static-vectors ctx)))

;;; --- ops --------------------------------------------------------------------

(defun rmsnorm! (x w out eps &optional (xo 0) (n (length w)))
  "ggml_rms_norm then ggml_mul on X[xo..xo+n): the sum of squares is taken in
   double, the scale is a float, and x is scaled before it is weighted.  The
   result goes to OUT at the same offset."
  (declare (type f32vec x w out) (type single-float eps) (type fixnum xo n)
           (optimize speed (safety 0)))
  (let* ((sum (loop for i of-type fixnum from xo below (+ xo n)
                    sum (coerce (* (aref x i) (aref x i)) 'double-float) of-type double-float))
         (scale (/ 1f0 (sqrt (coerce (+ (/ sum n) eps) 'single-float)))))
    (declare (type single-float scale))
    (dotimes (i n out)
      (setf (aref out (+ xo i)) (* (* (aref x (+ xo i)) scale) (aref w i))))))

(defun rope-table (head-dim pos base)
  "(VALUES cos sin) for position POS: theta is advanced by repeated
   multiplication, as ggml_rope_cache_init does, not by a fresh pow per
   pair: the two differ in the last bits and those bits reach the logits.
   The same for every head, Q's and K's."
  (declare (type fixnum head-dim pos) (type single-float base))
  (let* ((half (floor head-dim 2))
         (cos (f32vec half)) (sin (f32vec half))
         (theta-scale (expt base (/ -2f0 head-dim)))
         (theta (coerce pos 'single-float)))
    (declare (type single-float theta theta-scale))
    (dotimes (i half (values cos sin))
      (setf (aref cos i) (cos theta) (aref sin i) (sin theta)
            theta (* theta theta-scale)))))

(defun rope-head! (x o head-dim neox cos sin)
  "Rotate the head of X at O by the table COS / SIN."
  (declare (type f32vec x cos sin) (type fixnum o head-dim) (optimize speed (safety 0)))
  (let ((half (floor head-dim 2)))
    (dotimes (i half x)
      (multiple-value-bind (a b) (if neox
                                     (values (+ o i) (+ o i half))
                                     (values (+ o (* 2 i)) (+ o (* 2 i) 1)))
        (let ((x0 (aref x a)) (x1 (aref x b)) (c (aref cos i)) (s (aref sin i)))
          (setf (aref x a) (- (* x0 c) (* x1 s))
                (aref x b) (+ (* x0 s) (* x1 c))))))))

(defun rope! (x n-heads head-dim pos base neox &optional (xo 0))
  "Rotate each head of X for position POS (see ROPE-TABLE)."
  (multiple-value-bind (cos sin) (rope-table head-dim pos base)
    (dotimes (h n-heads x)
      (rope-head! x (+ xo (* h head-dim)) head-dim neox cos sin))))

(defun qk-prep! (pool m l q k pos &optional (qo 0) (ko 0))
  "HEAD-NORMS! then ROPE! of Q (at QO) and K (at KO) for position POS, a head
   per unit of work across POOL: each head's arithmetic is the serial
   code's, so any number of threads gives its bits."
  (let* ((hd (model-head-dim m)) (nh (model-n-head m)) (nkv (model-n-kv-head m))
         (eps (model-eps m)) (neox (model-rope-neox m))
         (qn (layer-q-norm l)) (kn (layer-k-norm l)))
    (multiple-value-bind (cos sin) (rope-table hd pos (model-rope-base m))
      (parallel-for (u (+ nh nkv) pool)
        (if (< u nh)
            (let ((o (+ qo (* u hd))))
              (when qn (rmsnorm! q qn q eps o))
              (rope-head! q o hd neox cos sin))
            (let ((o (+ ko (* (- u nh) hd))))
              (when kn (rmsnorm! k kn k eps o))
              (rope-head! k o hd neox cos sin)))))))

(defmacro with-attention-kernels ((dot axpy) (kc vc q out) &body body)
  "Run BODY with (DOT k-offset q-offset hd) and (AXPY w v-offset out-offset hd)
   bound to the NEON kernels when this machine has them, else the portable
   twins that define their bits."
  (let ((portable `(flet ((,dot (ko qo hd) (f32-dot16 ,kc ko ,q qo hd))
                          (,axpy (w vo oo hd) (f32-axpy ,out oo ,vc vo w hd)))
                     (declare (inline ,dot ,axpy) (ignorable #',dot #',axpy))
                     ,@body)))
    #-(or modus (and sbcl arm64)) portable
    ;; modus: the f32x4 twins (neon-modus.lisp); head dims are multiples of 16
    #+modus
    `(flet ((,dot (ko qo hd) (%modus-f32-dot16 ,kc ko ,q qo hd))
            (,axpy (w vo oo hd) (%modus-f32-axpy ,out oo ,vc vo w hd)))
       (declare (inline ,dot ,axpy) (ignorable #',dot #',axpy))
       ,@body)
    #+(and sbcl arm64)
    `(if (neon-active-p)
         (sb-sys:with-pinned-objects (,kc ,vc ,q ,out)
           (let ((ks (sb-sys:vector-sap ,kc)) (vs (sb-sys:vector-sap ,vc))
                 (qs (sb-sys:vector-sap ,q)) (os (sb-sys:vector-sap ,out)))
             (flet ((,dot (ko qo hd)
                      (declare (type fixnum ko qo hd))
                      (%f32-dot16 (sb-sys:sap+ ks (* 4 ko)) (sb-sys:sap+ qs (* 4 qo)) (ash hd -4)))
                    (,axpy (w vo oo hd)
                      (declare (type fixnum vo oo hd) (type single-float w))
                      (%f32-axpy4 (sb-sys:sap+ os (* 4 oo)) (sb-sys:sap+ vs (* 4 vo)) w (ash hd -2))))
               (declare (inline ,dot ,axpy))
               ,@body)))
         ,portable)))

(defun attend-head! (ctx layer-index q qo out n h)
  "One query head: OUT[qo..] = softmax(q·K / sqrt(hd)) · V over positions
   0..N-1, Q's head H starting at QO.  Query heads share KV heads in groups
   (GQA).  The dot products are summed in F32-DOT16's order."
  (declare (type f32vec q out) (type fixnum layer-index qo n h))
  (let* ((m (context-model ctx))
         (hd (model-head-dim m))
         (group (floor (model-n-head m) (model-n-kv-head m)))
         (kvd (* (model-n-kv-head m) hd))
         (kc (svref (context-k-cache ctx) layer-index))
         (vc (svref (context-v-cache ctx) layer-index))
         (scale (/ 1f0 (sqrt (coerce hd 'single-float))))
         (scores (f32vec n))
         (ko (* (floor h group) hd))
         (mx most-negative-single-float))
    (declare (type fixnum hd group kvd ko) (type f32vec kc vc scores)
             (type single-float scale mx)
             (optimize speed (safety 0)))
    (assert (zerop (mod hd 16)))
    (with-attention-kernels (dot axpy) (kc vc q out)
      (dotimes (p n)
        (let ((s (* (the single-float (dot (+ (* p kvd) ko) qo hd)) scale)))
          (setf (aref scores p) s)
          (when (> s mx) (setf mx s))))
      ;; ggml_vec_soft_max_f32: exp in float, the sum in double.
      (let ((sum 0d0))
        (declare (type double-float sum))
        (dotimes (p n)
          (let ((e (exp (- (aref scores p) mx))))
            (setf (aref scores p) e)
            (incf sum e)))
        (let ((inv (coerce (/ 1d0 sum) 'single-float)))
          (dotimes (p n) (setf (aref scores p) (* (aref scores p) inv)))))
      (dotimes (i hd) (setf (aref out (+ qo i)) 0f0))
      (dotimes (p n)
        (axpy (aref scores p) (+ (* p kvd) ko) qo hd)))))

(defun attention! (ctx layer-index)
  "Every query head of the current token, in parallel."
  (let* ((m (context-model ctx))
         (hd (model-head-dim m))
         (n (1+ (context-pos ctx))))
    (parallel-for (h (model-n-head m) (model-pool m))
      (attend-head! ctx layer-index (context-q ctx) (* h hd) (context-att ctx) n h))))

(defun head-norms! (l q k m &optional (qo 0) (ko 0))
  "qwen3's Q and K norms: each head of Q at QO and of K at KO RMS-normalized
   and weighted, before RoPE (llama.cpp's attn_q_norm / attn_k_norm).  A
   no-op for a model without them."
  (when (layer-q-norm l)
    (let ((hd (model-head-dim m)) (eps (model-eps m)))
      (dotimes (h (model-n-head m))
        (rmsnorm! q (layer-q-norm l) q eps (+ qo (* h hd))))
      (dotimes (h (model-n-kv-head m))
        (rmsnorm! k (layer-k-norm l) k eps (+ ko (* h hd)))))))

(defun add! (x y &optional (end (length x)))
  (declare (type f32vec x y) (type fixnum end) (optimize speed (safety 0)))
  (dotimes (i end x) (incf (aref x i) (aref y i))))

(defun swiglu-par! (pool a b &optional (end (length a)))
  "SWIGLU! across POOL, a range of elements each (elementwise: the same bits)."
  (pool-run pool (lambda (i n)
                   (multiple-value-bind (s e) (share end i n)
                     (swiglu! a b e s)))))

(defun swiglu! (a b &optional (end (length a)) (start 0))
  "A = silu(A) * B, silu(x) = x/(1+e^-x).  A gate below about -88.7 makes
   e^-x overflow; C's expf gives infinity and silu -0.0, which is ggml's
   answer, so SBCL's overflow trap is masked here (modus gives infinity as
   it is).  Qwen3-4B reaches such gates on long prompts."
  (declare (type f32vec a b) (type fixnum end) (optimize speed (safety 0)))
  (declare (type fixnum start))
  (flet ((run ()
           (loop for i of-type fixnum from start below end
                 do (let ((x (aref a i)))
                      (setf (aref a i) (* (/ x (+ 1f0 (exp (- x)))) (aref b i)))))
           a))
    (declare (inline run))
    #+sbcl (sb-int:with-float-traps-masked (:overflow :inexact) (run))
    #-sbcl (run)))

;;; --- one token --------------------------------------------------------------

(defvar *trace* nil
  "When non-NIL, a function (NAME VECTOR) called on each intermediate of a
   forward pass, named as llama.cpp's graph names them, to diff against
   llama-eval-callback.")

(defmacro traced (name vec)
  `(when *trace* (funcall *trace* ,name ,vec)))

(defun forward (ctx token &key (logits t))
  "Run TOKEN at the next position; the logits (if LOGITS) land in the context.
   With SBCL's float overflow trap masked, as C runs (see POOL-WORKER)."
  #+sbcl (sb-int:with-float-traps-masked (:overflow :inexact) (forward-1 ctx token logits))
  #-sbcl (forward-1 ctx token logits))

(defun forward-1 (ctx token logits)
  (when (model-impl (context-model ctx))
    (return-from forward-1 (if (ink2-p (model-impl (context-model ctx)))
                               (ink2-context-forward ctx token logits)
                               (ds4f-context-forward ctx token logits))))
  #+(and sbcl darwin)
  (when (model-gpu (context-model ctx))
    (return-from forward-1 (gpu-forward ctx token logits)))
  #+(and sbcl linux)
  (when (model-cuda (context-model ctx))
    (return-from forward-1 (cuda-forward ctx token logits)))
  (when (model-d3d (context-model ctx))
    (return-from forward-1 (funcall 'd3d-forward ctx token logits)))
  (when (model-recurrent-p (context-model ctx))
    (return-from forward-1 (forward-qwen35 ctx token :logits logits)))
  (let* ((m (context-model ctx))
         (pool (model-pool m))
         (pos (context-pos ctx))
         (hd (model-head-dim m))
         (kvd (* (model-n-kv-head m) hd))
         (x (context-x ctx)) (h (context-h ctx))
         (xq (context-xq ctx)) (hq (context-hq ctx)))
    (when (>= pos (context-n-ctx ctx))
      (error "context is full (~D tokens)" (context-n-ctx ctx)))
    (embed-row! (model-token-embd m) token x)
    (traced "embd" x)
    (loop for li below (model-n-layer m)
          for l = (svref (model-layers m) li)
          do (rmsnorm! x (layer-attn-norm l) h (model-eps m))
             (traced (format nil "attn_norm-~D" li) h)
             (quantize-act-par! pool h xq)
             (qmatvec! pool (layer-wq l) xq (context-q ctx) (layer-bq l))
             (qmatvec! pool (layer-wk l) xq (context-k ctx) (layer-bk l))
             (qmatvec! pool (layer-wv l) xq (context-v ctx) (layer-bv l))
             (traced (format nil "Qcur-~D" li) (context-q ctx))
             (traced (format nil "Kcur-~D" li) (context-k ctx))
             (traced (format nil "Vcur-~D" li) (context-v ctx))
             (qk-prep! pool m l (context-q ctx) (context-k ctx) pos)
             (replace (svref (context-k-cache ctx) li) (context-k ctx) :start1 (* pos kvd))
             (replace (svref (context-v-cache ctx) li) (context-v ctx) :start1 (* pos kvd))
             (traced (format nil "Qrope-~D" li) (context-q ctx))
             (traced (format nil "Krope-~D" li) (context-k ctx))
             (attention! ctx li)
             (traced (format nil "kqv_out-~D" li) (context-att ctx))
             (quantize-act-par! pool (context-att ctx) xq)
             (qmatvec! pool (layer-wo l) xq h)
             (traced (format nil "attn_out-~D" li) h)
             (when (steer-wants-p li :attn) (steer-rows! h li :attn 1 (model-d m)))
             (add! x h)
             (traced (format nil "ffn_inp-~D" li) x)
             (rmsnorm! x (layer-ffn-norm l) h (model-eps m))
             (traced (format nil "ffn_norm-~D" li) h)
             (quantize-act-par! pool h xq)
             (qmatvec! pool (layer-wgate l) xq (context-ffn-a ctx))
             (qmatvec! pool (layer-wup l) xq (context-ffn-b ctx))
             (traced (format nil "ffn_gate-~D" li) (context-ffn-a ctx))
             (traced (format nil "ffn_up-~D" li) (context-ffn-b ctx))
             (swiglu-par! pool (context-ffn-a ctx) (context-ffn-b ctx))
             (traced (format nil "ffn_swiglu-~D" li) (context-ffn-a ctx))
             (quantize-act-par! pool (context-ffn-a ctx) hq)
             (qmatvec! pool (layer-wdown l) hq h)
             (traced (format nil "ffn_out-~D" li) h)
             (when (steer-wants-p li :ffn) (steer-rows! h li :ffn 1 (model-d m)))
             (add! x h)
             (traced (format nil "l_out-~D" li) x))
    (incf (context-pos ctx))
    (when logits
      (rmsnorm! x (model-output-norm m) h (model-eps m))
      (quantize-act-par! pool h xq)
      (qmatvec! pool (model-output m) xq (context-logits ctx)))
    ctx))

(defun argmax (v)
  (declare (type f32vec v))
  (let ((best 0))
    (dotimes (i (length v) best)
      (when (> (aref v i) (aref v best)) (setf best i)))))

(defun tokenize (model text &rest keys)
  (apply #'tokenize-with (model-vocab model) text keys))

(defun detokenize (model ids)
  (detokenize-with (model-vocab model) ids))

(defun free-context (ctx)
  "Release CTX's KV cache and recurrent state now, rather than when CTX is
   collected (and on modus, which has no finalizers, rather than never);
   CTX is unusable afterwards.  Harmless to call twice."
  (disown-static-vectors ctx)
  #+(and sbcl linux) (free-cuda-state ctx)
  #+(and sbcl darwin) (free-gpu-states ctx)
  (when (getf (context-plist ctx) :d3d) (funcall 'free-d3d-state ctx))
  (map nil #'free-static-vector (context-static-vectors ctx))
  (setf (context-k-cache ctx) nil (context-v-cache ctx) nil)
  (remf (context-plist ctx) :q35)
  ;; a DeepSeek context's caches (and their copies on the device)
  (when (getf (context-plist ctx) :ds4f) (funcall 'ds4f-context-reset ctx))
  (when (getf (context-plist ctx) :ink2) (funcall 'ink2-context-reset ctx))
  ctx)

(defun greedy (model prompt n &key (ctx nil ctx-p))
  "The N tokens greedy decoding produces after PROMPT (a string or ids)."
  (let ((ctx (if ctx-p ctx (make-context model)))
        (ids (if (stringp prompt) (tokenize model prompt) prompt)))
    (unwind-protect
         (progn
           (eval-tokens ctx ids)
           (loop repeat n
                 for tok = (argmax (context-logits ctx))
                 collect tok
                 do (forward ctx tok)))
      (unless ctx-p (free-context ctx)))))

;; its own function, calling nothing: some compilers box a float held across a call
(defun %best-into (logits ids vals)
  "The most likely tokens of LOGITS, best first: their numbers into IDS and scores into VALS, which hold as many as are
   wanted.  One pass: a token costs one compare unless it beats the last one held."
  (declare (type f32vec logits vals) (type (simple-array fixnum (*)) ids) (optimize speed))
  (let ((last (1- (length vals))) (n (length logits)))
    (declare (type fixnum last n))
    (dotimes (i n ids)
      (declare (type fixnum i))
      (when (> (aref logits i) (aref vals last))
        ;; insert, shifting the smaller ones down
        (let ((j last))
          (declare (type fixnum j))
          (loop while (and (> j 0) (> (aref logits i) (aref vals (1- j))))
                do (setf (aref vals j) (aref vals (1- j)) (aref ids j) (aref ids (1- j)))
                   (decf j))
          (setf (aref vals j) (aref logits i) (aref ids j) i))))))

(defun best-tokens (logits k)
  "The numbers of the K most likely tokens, most likely first, and their scores: two vectors."
  (declare (type f32vec logits) (type fixnum k))
  (let* ((k (min k (length logits)))
         (ids (make-array k :element-type 'fixnum :initial-element 0))
         (vals (make-array k :element-type 'single-float :initial-element most-negative-single-float)))
    (when (plusp k) (%best-into logits ids vals))
    (values ids vals)))

(defun top-logprobs (logits k)
  "The K most likely tokens as (id . logprob), most likely first.  The
   normaliser is summed in double, like everything else that reduces a
   whole vocabulary."
  (declare (type f32vec logits) (type fixnum k))
  (multiple-value-bind (ids vals) (best-tokens logits k)
    (declare (type f32vec vals))
    (let ((mx (reduce #'max logits)) (z 0d0))
      (declare (type double-float z))
      (dotimes (i (length logits))
        (setq z (+ z (exp (coerce (- (aref logits i) mx) 'double-float)))))
      (let ((lz (log z)))
        (loop for id across ids for val across vals collect (cons id (- val mx lz)))))))

(defun replace-model-pool (into from threads)
  "Make INTO share FROM's weights but run on a fresh pool of THREADS."
  (loop for slot in (sb-mop:class-slots (class-of from))
        for name = (sb-mop:slot-definition-name slot)
        do (setf (slot-value into name) (slot-value from name)))
  (setf (model-pool into) (make-pool threads))
  into)
