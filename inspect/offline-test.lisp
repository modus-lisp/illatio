;;;; inspect/offline-test.lisp — the engine's pieces on synthetic data, in seconds.
;;;;
;;;; No weights, GPU or network.  Each piece is checked against something it had no part
;;;; in: binary16 against exact rational arithmetic; the GGUF and safetensors readers
;;;; against files written here from the formats' specs; the Q8_0 product against the
;;;; same sums in double; byte-level BPE against merges worked by hand; the
;;;; pre-tokenizer against what its regex matches.  Run by bin/test, through
;;;; (asdf:test-system "illatio").  The checks against llama.cpp, ds4 and PyTorch need
;;;; their models and are run by hand (the other inspect/*-test.lisp).

(defpackage #:illatio.offline-test
  (:use #:cl)
  (:local-nicknames (#:i #:illatio))
  (:export #:run))

(in-package #:illatio.offline-test)

(defvar *failures* 0)

(defun check (ok what)
  (format t "~&  ~:[FAIL~;ok  ~] ~A~%" ok what)
  (unless ok (incf *failures*))
  ok)

(defun temp-file (name)
  (merge-pathnames (format nil "illatio-test-~D-~A" (random 1000000 (make-random-state t)) name)
                   (uiop:ensure-directory-pathname (or (uiop:getenv "TMPDIR") "/tmp"))))

;;; --- binary16 ------------------------------------------------------------------------

(defun half-value (h)
  "Binary16 H as an exact rational (NIL for infinities and NaNs), from IEEE 754."
  (let ((s (if (logbitp 15 h) -1 1)) (e (ldb (byte 5 10) h)) (m (ldb (byte 10 0) h)))
    (cond ((= e 31) nil)
          ((= e 0) (* s m (expt 2 -24)))
          (t (* s (+ 1024 m) (expt 2 (- e 25)))))))

(defun nearest-half (x)
  "The binary16 nearest the single X, ties to even, by searching the finite halves'
   exact values.  Positive X only; NIL past the largest (65504 + half an ulp)."
  (let ((r (rational x)) (best nil) (best-d nil))
    (dotimes (h #x7c00)
      (let ((d (abs (- (half-value h) r))))
        (when (or (null best-d) (< d best-d) (and (= d best-d) (evenp h)))
          (setf best h best-d d))))
    (and (< r (+ 65504 16)) best)))

(defun test-half ()
  (format t "~&--- binary16~%")
  (check (loop for h below 65536
               for v = (half-value h)
               always (if v
                          (and (= (rational (i::half-to-single h)) v)
                               ;; -0 keeps its sign
                               (= (i::single-to-half (i::half-to-single h)) h))
                          (let ((f (i::half-to-single h)))
                            (if (zerop (ldb (byte 10 0) h))
                                (= (abs f) sb-ext:single-float-positive-infinity)
                                (sb-ext:float-nan-p f)))))
         "every binary16 decodes to its exact value and encodes back to itself")
  (let ((state (sb-ext:seed-random-state 7)))
    (check (loop repeat 300
                 for x = (* (random 1f0 state) (expt 2f0 (- (random 40 state) 26)))
                 always (eql (i::single-to-half x) (nearest-half x)))
           "300 random singles round to the nearest binary16"))
  (check (and (= (i::single-to-half (+ 1f0 (expt 2f0 -11))) #x3c00)          ; a tie: to even
              (= (i::single-to-half (+ 1f0 (* 3 (expt 2f0 -11)))) #x3c02)    ; a tie: to even, up
              (= (i::single-to-half 65520f0) #x7c00)                          ; past the largest
              (= (i::single-to-half (expt 2f0 -25)) 0)                        ; half the smallest: to 0
              (= (i::single-to-half (* 3 (expt 2f0 -26))) 1))                 ; just over: the smallest
         "ties go to even, overflow to infinity, underflow to zero"))

;;; --- GGUF, written from ggml/docs/gguf.md ---------------------------------------------

(defun u (out n v) (dotimes (k n) (write-byte (ldb (byte 8 (* 8 k)) v) out)))
(defun gstr (out s)
  (let ((b (sb-ext:string-to-octets s :external-format :utf-8)))
    (u out 8 (length b)) (write-sequence b out)))

(defun write-gguf (path kvs tensors)
  "KVS: (key type value), types 4 u32, 5 i32, 6 f32, 8 string, 10 u64, (9 et) arrays.
   TENSORS: (name dims ggml-type-code bytes), placed in order at 32-byte alignment."
  (with-open-file (o path :direction :output :element-type '(unsigned-byte 8) :if-exists :supersede)
    (u o 4 #x46554747) (u o 4 3) (u o 8 (length tensors)) (u o 8 (length kvs))
    (labels ((val (type v)
               (cond ((consp type)
                      (u o 4 (second type)) (u o 8 (length v))
                      (map nil (lambda (x) (val (second type) x)) v))
                     ((member type '(4 5)) (u o 4 (ldb (byte 32 0) v)))
                     ((= type 6) (u o 4 (i::single-bits v)))
                     ((= type 8) (gstr o v))
                     ((= type 10) (u o 8 v)))))
      (loop for (key type v) in kvs
            do (gstr o key) (u o 4 (if (consp type) 9 type)) (val type v)))
    (let ((offset 0))
      (loop for (name dims type bytes) in tensors
            do (gstr o name) (u o 4 (length dims)) (dolist (d dims) (u o 8 d)) (u o 4 type) (u o 8 offset)
               (setf offset (* 32 (ceiling (+ offset (length bytes)) 32)))))
    (loop while (plusp (mod (file-position o) 32)) do (write-byte 0 o))
    (loop for (nil nil nil bytes) in tensors
          do (write-sequence bytes o)
             (loop while (plusp (mod (file-position o) 32)) do (write-byte 0 o)))))

(defun q8-0-bytes (rows cols quants scales)
  "ROWS x COLS as Q8_0 blocks: QUANTS the int8s row-major, SCALES the binary16 bits."
  (let ((out (make-array (* rows (/ cols 32) 34) :element-type '(unsigned-byte 8))))
    (dotimes (b (* rows (/ cols 32)) out)
      (setf (aref out (* b 34)) (ldb (byte 8 0) (aref scales b))
            (aref out (+ 1 (* b 34))) (ldb (byte 8 8) (aref scales b)))
      (dotimes (j 32)
        (setf (aref out (+ 2 j (* b 34))) (ldb (byte 8 0) (aref quants (+ j (* b 32)))))))))

(defun test-gguf-and-q8 ()
  (format t "~&--- GGUF, Q8_0~%")
  (let* ((path (temp-file "t.gguf"))
         (state (sb-ext:seed-random-state 11))
         (rows 8) (cols 128) (nb (* rows (/ cols 32)))
         (quants (coerce (loop repeat (* rows cols) collect (- (random 255 state) 127)) 'vector))
         ;; scales: binary16s of moderate size, so the products stay well inside a single's range
         (scales (coerce (loop repeat nb collect (i::single-to-half (* (+ 0.5f0 (random 1f0 state)) 1f-2))) 'vector))
         (f32s (coerce (loop repeat 6 collect (- (random 2f0 state) 1f0)) 'vector))
         (f32-bytes (let ((b (make-array 24 :element-type '(unsigned-byte 8))))
                      (dotimes (k 6 b)
                        (dotimes (j 4) (setf (aref b (+ j (* 4 k))) (ldb (byte 8 (* 8 j)) (i::single-bits (aref f32s k)))))))))
    (unwind-protect
         (progn
           (write-gguf path `(("general.architecture" 8 "test")
                              ("test.block_count" 4 3)
                              ("test.offset" 5 -7)
                              ("test.eps" 6 1f-6)
                              ("test.big" 10 ,(expt 2 40))
                              ("test.names" (9 8) #("a" "βγ" ""))
                              ("test.ids" (9 5) #(1 -2 3)))
                       `(("w" (,cols ,rows) 8 ,(q8-0-bytes rows cols quants scales))
                         ("v" (6) 0 ,f32-bytes)))
           (let ((g (i:read-gguf path)))
             (check (and (equal (i:meta g "general.architecture") "test")
                         (eql (i:meta g "test.block_count") 3)
                         (eql (i:meta g "test.offset") -7)
                         (eql (i:meta g "test.eps") 1f-6)
                         (eql (i:meta g "test.big") (expt 2 40))
                         (equalp (i:meta g "test.names") #("a" "βγ" ""))
                         (equalp (i:meta g "test.ids") #(1 -2 3))
                         (eq (i:meta g "test.missing" :none) :none))
                    "metadata of each type reads back")
             (let ((w (i::gguf-tensor g "w")))
               (check (and (equal (i::tensor-info-dims w) (list cols rows)) (eq (i::tensor-info-type w) :q8_0)
                           (= (i::tensor-bytes w) (* nb 34)))
                      "the tensor directory: dims, type, size"))
             (check (equalp (i::load-f32 g "v") f32s) "an F32 tensor reads back bit for bit")
             (let ((m (i::load-q8mat g "w"))
                   (wf (i::load-f32 g "w")))
               (check (and (= (i::q8mat-rows m) rows) (= (i::q8mat-cols m) cols)
                           (loop for k below (* rows cols)
                                 always (and (= (i::i8-ref (i::q8mat-quants m) k) (aref quants k))
                                             (= (aref wf k) (* (i::half-to-single (aref scales (floor k 32)))
                                                               (aref quants k))))))
                      "Q8_0 blocks: each weight is its int8 times its block's binary16 scale")
               ;; an activation, quantized as ggml does
               (let* ((x (let ((v (i::f32vec cols)))
                           (dotimes (k cols v) (setf (aref v k) (- (random 4f0 state) 2f0)))))
                      (xv (i::quantize-q8! x (i::make-q8vec cols)))
                      (xq (i::q8vec-quants xv)) (xs (i::q8vec-scales xv)))
                 (check (loop for b below (/ cols 32)
                              for amax = (loop for j from (* 32 b) below (* 32 (1+ b)) maximize (abs (aref x j)))
                              for d = (/ amax 127f0)
                              always (and (= (aref xs b) (i::half-to-single (i::single-to-half d)))
                                          (loop for j from (* 32 b) below (* 32 (1+ b))
                                                always (= (i::i8-ref xq j) (round (* (aref x j) (/ 1f0 d)))))))
                        "quantize-q8!: d = amax/127 stored as binary16, q = round-half-even(x/d)")
                 (let ((out (i::f32vec rows)) (pool (i::make-pool 2)))
                   (unwind-protect (i::matvec! pool m xv out) (i::pool-stop! pool))
                   (check (loop for r below rows
                                for terms = (loop for b below (/ cols 32)
                                                  collect (* (loop for j from (* 32 b) below (* 32 (1+ b))
                                                                   sum (* (aref quants (+ j (* r cols))) (i::i8-ref xq j)))
                                                             (float (aref (i::q8mat-scales m) (+ b (* r (/ cols 32)))) 1d0)
                                                             (float (aref xs b) 1d0)))
                                for exact = (reduce #'+ terms)
                                always (<= (abs (- (aref out r) exact))
                                           (* 1d-6 (reduce #'+ (mapcar #'abs terms)))))
                          "matvec! on two threads = the integer block sums, scaled, in double"))))))
      (ignore-errors (delete-file path)))))

;;; --- safetensors ---------------------------------------------------------------------

(defun test-safetensors ()
  (format t "~&--- safetensors~%")
  (let* ((path (temp-file "t.safetensors"))
         (floats '(1.5f0 -2.25f0 0f0 3f-3))
         (header (format nil "{\"__metadata__\":{\"format\":\"pt\"},~
                              \"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},~
                              \"b.w\":{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[16,22]},~
                              \"t\\u00e9\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[22,23]}}"))
         (hb (sb-ext:string-to-octets header :external-format :utf-8)))
    (unwind-protect
         (progn
           (with-open-file (o path :direction :output :element-type '(unsigned-byte 8) :if-exists :supersede)
             (u o 8 (length hb)) (write-sequence hb o)
             (dolist (f floats) (u o 4 (i::single-bits f)))
             ;; BF16: a single's top half; 1.0, -0.5, 256
             (dolist (f '(1f0 -0.5f0 256f0)) (u o 2 (ash (i::single-bits f) -16)))
             (write-byte 200 o))
           (let ((st (i::open-safetensors path)))
             (check (and (i::st-has st "a") (i::st-has st "b.w") (i::st-has st "té")
                         (not (i::st-has st "__metadata__"))
                         (equal (i::st-tensor st "a") '("F32" (2 2) 0 16)))
                    "the header: names (an escape decoded), dtypes, shapes, spans")
             (check (equalp (coerce (i::st-floats st "a") 'list) floats) "F32 reads back bit for bit")
             (check (equalp (coerce (i::st-floats st "b.w") 'list) '(1f0 -0.5f0 256f0)) "BF16 widens exactly")
             (check (= (aref (i::stfile-bytes st) (i::st-offset st "té")) 200) "a tensor's offset is past the header")))
      (ignore-errors (delete-file path)))))

;;; --- the tokenizer -------------------------------------------------------------------

(defun test-tokenizer ()
  (format t "~&--- tokenizer~%")
  ;; the qwen2 pre-tokenizer's regex, worked by hand:
  ;;   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  (check (equal (i::split-words (format nil "Hello world's 123  x~%~%ok!!") :digits 1)
                (list "Hello" " world" "'s" " " "1" "2" "3" " " " x" (format nil "~%~%") "ok" "!!"))
         "qwen2's pre-tokenizer: contractions, a digit a word, spaces before a word")
  (check (equal (i::split-words "x 12345" :digits 3) '("x" " " "123" "45"))
         "llama3's: up to three digits a word")
  ;; a byte-level BPE vocabulary: the 256 byte pieces, then merges
  (let* ((bytes (loop for b below 256 collect (string (aref i::*byte-char* b))))
         (merged '("he" "ll" "hell" "hello" "Ġhello" "lo"))
         (pieces (coerce (append bytes merged '("<|end|>")) 'vector))
         (g (i::%make-gguf)))
    (flet ((set-meta (k v) (setf (gethash k (i::gguf-metadata g)) v))
           (id (p) (position p pieces :test #'string=)))
      (set-meta "tokenizer.ggml.model" "gpt2")
      (set-meta "tokenizer.ggml.pre" "qwen2")
      (set-meta "tokenizer.ggml.tokens" pieces)
      (set-meta "tokenizer.ggml.token_type"
                (coerce (append (make-list (+ 256 (length merged)) :initial-element 1) '(3)) 'vector))
      ;; "l o" ranks after "he ll": in "hello", "ll" is taken before "lo" could be
      (set-meta "tokenizer.ggml.merges" #("h e" "l l" "he ll" "l o" "hell o" "Ġ hello"))
      (let ((v (i::make-vocab-from-gguf g)))
        (check (equal (i::tokenize-with v "hello hello<|end|>lo")
                      (list (id "hello") (id "Ġhello") (id "<|end|>") (id "lo")))
               "merges in rank order; a special cut out whole")
        (check (equal (i::tokenize-with v "hel") (list (id "he") (id "l")))
               "a word whose merges run out keeps its pieces")
        (let* ((text (format nil "héllo ✓ 𝄞~%	end"))
               (ids (i::tokenize-with v text)))
          (check (and (string= (i::detokenize-with v ids) text)
                      ;; "héllo": h, é's two bytes, ll, o
                      (equal (subseq ids 0 5)
                             (list (id "h") (id (string (code-char #xc3))) (id (string (code-char #xa9)))
                                   (id "ll") (id "o"))))
                 "any UTF-8 round-trips, unmerged bytes one token each"))))))

;;; --- sampling ------------------------------------------------------------------------

(defun test-sampler ()
  (format t "~&--- sampling~%")
  (let ((logits (make-array 5 :element-type 'single-float :initial-contents '(0f0 3f0 -1f0 2.5f0 1f0))))
    (check (= (i:sample (i:make-sampler :temperature 0) logits) 1) "temperature 0 is the argmax")
    (let ((tl (i:top-logprobs logits 2))
          (z (log (reduce #'+ (map 'list (lambda (x) (exp (float x 1d0))) logits)))))
      (check (and (equal (mapcar #'car tl) '(1 3))
                  (< (abs (- (cdr (first tl)) (- 3d0 z))) 1d-5))
             "top-logprobs: the best first, log-probabilities normalized"))
    (let* ((r (sb-ext:seed-random-state 7))
           (many (make-array 5000 :element-type 'single-float
                                  :initial-contents (loop repeat 5000 collect (/ (float (- (random 900 r) 450) 1f0) 16))))
           (sorted (stable-sort (loop for i below 5000 collect i) #'> :key (lambda (i) (aref many i)))))
      (check (equal (coerce (i:best-tokens many 40) 'list) (subseq sorted 0 40))
             "best-tokens: as a stable sort puts them, equal scores by number"))
    (let* ((s (i:make-sampler :temperature 1 :top-k 2 :top-p 1 :min-p 0 :seed 1))
           (draws (loop repeat 2000 collect (i:sample s logits))))
      (check (and (subsetp draws '(1 3))
                  ;; P(1) = e^3 / (e^3 + e^2.5) = 0.62
                  (< 0.57 (/ (count 1 draws) 2000) 0.67))
             "top-k 2 draws only the two best, in proportion"))
    (let ((a (i:make-sampler :temperature 0.8 :seed 42)) (b (i:make-sampler :temperature 0.8 :seed 42)))
      (check (equal (loop repeat 50 collect (i:sample a logits)) (loop repeat 50 collect (i:sample b logits)))
             "a seed repeats its draws"))))

;;; --- tool calls out of a reply (moved here from render-test.lisp: no model needed) ----

(defun test-tool-calls ()
  (format t "~&--- tool calls~%")
  (let ((tools (json-simple:parse "[{\"type\":\"function\",\"function\":{\"name\":\"Read\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}}}}},{\"type\":\"function\",\"function\":{\"name\":\"Edit\",\"parameters\":{\"type\":\"object\",\"properties\":{\"old\":{\"type\":\"string\"},\"all\":{\"type\":\"boolean\"}}}}}]")))
    (flet ((reply (text) (multiple-value-list (i::qwen35-parse-reply text nil tools)))
           (jget (&rest keys) (apply #'i::jget keys)))
      (destructuring-bind (content calls reasoning)
          (reply (format nil "Reading it.~%~%<tool_call>~%<function=Read>~%<parameter=path>~%a.txt~%</parameter>~%<parameter=limit>~%20~%</parameter>~%</function>~%</tool_call>"))
        (check (and (equal content "Reading it.") (null reasoning) (= 1 (length calls))
                    (equal (jget (first calls) "function" "arguments") "{\"path\":\"a.txt\",\"limit\":20}"))
               "an XML call is parsed, its integer typed by the schema"))
      (destructuring-bind (content calls reasoning)
          (reply (format nil "<tool_call>~%<function=Edit>~%<parameter=old>~%(defun f ()~%  1)~%</parameter>~%<parameter=all>~%true~%</parameter>~%</function>~%</tool_call>~%<tool_call>~%<function=Read>~%<parameter=path>~%b~%</function>"))
        (declare (ignore reasoning))
        (check (and (equal content "") (= 2 (length calls))
                    (equal (jget (first calls) "function" "arguments") "{\"old\":\"(defun f ()\\n  1)\",\"all\":true}")
                    (equal (jget (second calls) "function" "arguments") "{\"path\":\"b\"}"))
               "two calls: a multi-line string kept, a boolean typed, an unclosed call still read"))
      (destructuring-bind (content calls reasoning)
          (reply (format nil "<tool_call>~%{\"name\": \"Read\", \"arguments\": {\"path\": \"z\"}}~%</tool_call>"))
        (declare (ignore content reasoning))
        (check (and (= 1 (length calls)) (equal (jget (first calls) "function" "arguments") "{\"path\":\"z\"}"))
               "a Hermes JSON call inside Qwen3.5's tags is read too"))
      (destructuring-bind (content calls reasoning)
          (multiple-value-list (i::qwen35-parse-reply (format nil "weighing it~%</think>~%~%Just text.") t tools))
        (check (and (equal content "Just text.") (null calls) (equal reasoning "weighing it"))
               "reasoning before </think> is split out"))
      (flet ((calls (text) (multiple-value-list (i::parse-tool-calls text))))
        (destructuring-bind (content calls)
            (calls (format nil "Sure.~%<tool_call>~%{\"name\": \"f\", \"arguments\": {\"a\": 1}}~%</tool_call>"))
          (check (and (equal content "Sure.") (= 1 (length calls))
                      (equal (jget (first calls) "function" "name") "f")
                      (equal (jget (first calls) "function" "arguments") "{\"a\":1}"))
                 "a tool call is parsed out of the reply"))
        (destructuring-bind (content calls)
            (calls (format nil "<tool_call>~%{{\"name\": \"f\", \"arguments\": {}}}~%</tool_call>"))
          (check (and (equal content "") (= 1 (length calls))) "the doubled-brace form parses"))
        (destructuring-bind (content calls) (calls "<tool_call>not json</tool_call> after")
          (check (and (null calls) (search "not json" content))
                 "a block that isn't JSON stays in the content"))))))

(defun run ()
  (setf *failures* 0)
  (format t "~&=== illatio offline ===~%")
  (test-half)
  (test-gguf-and-q8)
  (test-safetensors)
  (test-tokenizer)
  (test-sampler)
  (test-tool-calls)
  (when (plusp *failures*) (error "illatio offline: ~D failures" *failures*))
  t)
