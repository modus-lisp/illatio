;;;; dense-kernels.lisp -- the kernels of d3d/dense.hlsl written in Lisp (vessel's kiln-shader), for a kiln-gpu whose
;;;; language is Lisp: a Kepler card under Modus.  D3D-DENSE.LISP runs either.
;;;;
;;;; The buffers and the constants are dense.hlsl's, kernel by kernel, and so is the arithmetic; the constants are at 1.
;;;; Only a matrix lies otherwise in its buffers (TILED).
;;;; One kernel multiplies for one token and for many: a token a column of groups.  What the HLSL leaves out by an IF is
;;;; a REPEAT of no rounds here: both arms of a CHOOSE are worked out, and a buffer not bound must not be read.

(defpackage #:illatio-kernels
  (:use #:cl #:kiln-shader)
  (:shadowing-import-from #:kiln-shader #:+ #:- #:* #:/ #:min #:max #:abs #:floor #:sqrt #:sin #:cos #:< #:> #:<= #:>=)
  (:export #:*dense-kernels*))

(in-package #:illatio-kernels)

(defun constant (i) (uniform-whole 1 i))
(defun rounds (n first step) "How many of FIRST, FIRST + STEP, ... (STEP a power of two, FIRST below it) are below N, 1 or more."
  (shift-right (+ (- n first) (cl:- step 1)) (cl:1- (integer-length step))))
(defun signed-byte-of (word k) (bits-of word (* 8 k) 8 t))
(defun when-set (test value function)
  "VALUE, or what FUNCTION makes of it where TEST holds: only there is FUNCTION's work done."
  (first (repeat (choose test 1 0) (list value) (lambda (k v) (declare (ignore k)) (list (funcall function v))))))

(defun halve (threads how)
  "The words the group's THREADS kept, made one by HOW, in word 0."
  (let ((i (thread)))
    (barrier threads)
    (loop for k = (ash threads -1) then (ash k -1) while (plusp k)
          do (keep i (funcall how (kept i) (kept (both-bits (+ i k) (cl:- threads 1)))) (< i k)) (barrier threads))
    (kept 0)))

;;; A matrix lies on the card in the order PRODUCT-Q8 reads it.  32 threads walk 32 rows, a thread four of them and
;;; every fourth block; what the 32 read at once, 16 bytes each, is 512 bytes in a row, so that no thread waits for a
;;; line of the card's small cache another set of rows has pushed out.  A tile is 32 rows: for every four blocks along
;;; them, for each half of a block, for each of a thread's four rows, 16 bytes for each thread.  Of the scales likewise,
;;; a thread's four rows' together.  Rows are made up to a multiple of 32, blocks to one of 4.
(defun tiled (blocks row block half)
  "Where the 16 bytes HALF of BLOCK in ROW are, and the block's scale: in words.  BLOCKS a row has."
  (let* ((fours (shift-right (+ blocks 3) 2)) (tile (* (shift-right row 5) fours)) (four (+ tile (shift-right block 2)))
         (thread (+ (both-bits row 28) (both-bits block 3))))
    (list (+ (* 1024 four) (* 512 half) (* 128 (both-bits row 3)) (* 4 thread))
          (+ (* 128 four) (* 4 thread) (both-bits row 3)))))

(defun repack-q8 ()
  "The file's blocks of 34 bytes (0) split into bytes (1) and scales (2), a matrix of rows of constant 1 blocks tiled."
  (let* ((b (+ (* 64 (+ (* 32768 (group 1)) (group))) (thread))) (from (* 34 b)) (blocks (constant 1)))
    (only-when (< b (constant 0)))
    (flet ((four-bytes (at)
             (let ((w (shift-right at 2)) (s (* 8 (both-bits at 3))))
               (either-bits (shift-right (fetch-whole 0 w) s) (shift-left (shift-left (fetch-whole 0 (+ w 1)) 1) (- 31 s))))))
      (let* ((scale (from-half (both-bits (four-bytes from) #xFFFF))) (words (loop for j below 8 collect (four-bytes (+ from (cl:+ 2 (cl:* 4 j))))))
             (row (to-integer (/ (+ (to-float b) 0.5) (to-float blocks)))) (block (- b (* row blocks))))
        (store 2 (second (tiled blocks row block 0)) scale)
        (loop for half below 2 do (store 1 (first (tiled blocks row block half)) (subseq words (cl:* 4 half) (cl:+ 4 (cl:* 4 half)))))))))

(defun embed-q8 ()
  (let* ((i (place 64)) (columns (constant 1)))
    (only-when (< i columns))
    (destructuring-bind (at scale) (tiled (shift-right columns 5) (constant 0) (shift-right i 5) (both-bits (shift-right i 4) 1))
      (store 2 (+ (constant 2) i) (* (to-float (signed-byte-of (fetch-whole 0 (+ at (both-bits (shift-right i 2) 3))) (both-bits i 3))) (fetch 1 scale))))))

(defun rmsnorm ()
  (let* ((i (thread)) (n (constant 0)) (from (+ (constant 3) (* (group) n))) (rounds (rounds n i 256)))
    (keep i (first (repeat rounds '(0.0) (lambda (k s) (let ((v (fetch 0 (+ from i (* 256 k))))) (list (+ s (* v v))))))))
    (let ((scale (/ 1.0 (sqrt (+ (/ (halve 256 #'+) (to-float n)) (uniform 1 2))))))
      (repeat rounds '() (lambda (k) (let ((j (+ i (* 256 k)))) (store 2 (+ from j) (* (fetch 0 (+ from j)) scale (fetch 1 j))) nil))))))

(defun quantize-q8 ()
  "A thread a block of 32."
  (let ((b (place 64)))
    (only-when (< b (constant 0)))
    (let* ((x (fetch 0 (+ (constant 1) (* 32 b)) 32)) (d (/ (reduce #'max (mapcar #'abs x)) 127.0)) (by (choose (is d 0.0) 0.0 (/ 1.0 d)))
           (words (loop for rest on x by #'cddddr
                        collect (reduce #'either-bits (loop for v in rest for k below 4
                                                            collect (shift-left (both-bits (nearest (* v by)) 255) (cl:* 8 k)))))))
      (store 2 b (from-half (to-half d)))
      (store 1 (* 8 b) words))))

(defun bytes-as-floats (word)
  "The four signed bytes of WORD as floats, the second and the fourth 256 times too big: with a sign's bit turned a byte
   is its value and 128, and in the lower end of a float's fraction a number.  Masks and additions, where taking the
   bytes out and converting them would be the card's slow instructions."
  (let* ((word (differing-bits word #x80808080)) (high (shift-right word 16)))
    (flet ((one (w mask off) (- (as-float (either-bits (both-bits w mask) #x4B000000)) (cl:+ 8388608.0 off))))
      (list (one word #xFF 128.0) (one word #xFF00 32768.0) (one high #xFF 128.0) (one high #xFF00 32768.0)))))

(defun product-q8 (rows-a-group parts)
  "ROWS-A-GROUP (32 or 64) rows a group, a token a column of groups.  A thread has four rows, and of their blocks one of
every four times PARTS (a power of two): most of the time a thread waits for memory, and a matrix of few rows has work
for the threads the card holds only when a row is many threads'."
  (let* ((i (thread)) (threads (cl:* rows-a-group parts)) (lane (both-bits i 3)) (token (group 1)) (rows (constant 0)) (blocks (constant 1)) (flags (constant 2))
         (own (both-bits i (cl:- rows-a-group 4))) (part (shift-right i (cl:1- (integer-length rows-a-group)))) (row (+ (* rows-a-group (group)) own)) (first (+ (* 4 part) lane)))
    (destructuring-bind (w scales) (tiled blocks row lane 0)
      (let ((sums (repeat (choose (< row rows) (rounds blocks first (cl:* 4 parts)) 0) '(0.0 0.0 0.0 0.0)
                          (lambda (k &rest sums)
                            (let* ((at (+ (* token blocks) first (* (cl:* 4 parts) k))) (scale (fetch 3 at)) (k (+ part (* parts k)))
                                   ;; a block is 32 numbers, taken in two halves: so many registers there are
                                   (alls (repeat 2 '(0.0 0.0 0.0 0.0)
                                                 (lambda (half &rest alls)
                                                   (let ((x (mapcar (lambda (word) (* (bytes-as-floats word) (list 1.0 (cl:/ 1.0 65536.0) 1.0 (cl:/ 1.0 65536.0))))
                                                                    (fetch-four 2 (+ (* 8 at) (* 4 half)) t)))
                                                         (w (+ w (* 512 (+ (* 2 k) half)))))
                                                     (loop for all in alls for r from 0
                                                           collect (loop for word in (fetch-four 0 (+ w (cl:* 128 r)) t) for x in x
                                                                         do (loop for w in (bytes-as-floats word) for x in x do (setq all (+ all (* w x))))
                                                                         finally (return all))))))))
                              (loop for sum in sums for all in alls for s in (fetch-four 1 (+ scales (* 128 k))) collect (+ sum (* all (* s scale)))))))))
        (loop for sum in sums for r from 0 do (keep (+ i (cl:* threads r)) sum))))
    (barrier (cl:* 4 threads))
    (let* ((mine (+ row lane)) (to (+ (constant 3) mine)) (out (+ (* token (constant 4)) to)) (from (+ own (* threads lane))))
      (only-when (both (< i rows-a-group) (< mine rows)))
      ;; each of the first threads adds up the parts of one row
      (let ((y (flet ((four (k) (flet ((lane (l) (kept (+ from (* rows-a-group k) l)))) (+ (+ (lane 0) (lane 1)) (+ (lane 2) (lane 3))))))
                 (if (cl:= parts 1) (four 0) (first (repeat parts '(0.0) (lambda (k y) (list (+ y (four k))))))))))
        (setq y (when-set (is (both-bits flags 1) 1) y (lambda (y) (+ y (fetch 5 to))))
              y (when-set (is (both-bits flags 2) 2) y (lambda (y) (+ y (fetch 4 out)))))
        (store 4 out y)))))
(defun tall-product-q8 () (product-q8 64 1))
(defun narrow-product-q8 () (product-q8 64 4))      ; 3 times as fast for 896 rows of 4864, 1.2 times slower for 4864 of 896

(defun rope-store ()
  "A group a head of a token, the queries' before the keys'."
  (let* ((n (constant 0)) (half (shift-right n 1)) (h (group)) (heads (constant 1)) (token (group 1)) (at (* (+ (constant 3) token) (* (constant 2) n)))
         (query (< h heads)) (rounds (rounds half (thread) 64)))
    (flet ((turn (k from to rest)
             (let* ((i (+ (thread) (* 64 k))) (neox (is (constant 4) 0))
                    (a (choose neox (* 2 i) i)) (b (choose neox (+ (* 2 i) 1) (+ i half)))
                    (c (fetch 5 (+ (* token n) i))) (s (fetch 5 (+ (* token n) half i))))
               (destructuring-bind (buffer from) from
                 (let* ((x (fetch buffer (+ from a))) (y (fetch buffer (+ from b))) (more (funcall rest a b)))
                   (store (first to) (+ (second to) a) (- (* x c) (* y s))) (store (first to) (+ (second to) b) (+ (* x s) (* y c)))
                   (loop for (buffer word v) in more do (store buffer word v))))
               nil)))
      (let* ((q (* n (+ (* token heads) h))) (mine (* n (- h heads))) (k (+ (* token (* (constant 2) n)) mine)) (to (+ at mine)))
        (repeat (choose query rounds 0) '() (lambda (r) (turn r (list 0 q) (list 0 q) (constantly nil))))
        (repeat (choose query 0 rounds) '()
                (lambda (r) (turn r (list 1 k) (list 3 to) (lambda (a b) (list (list 4 (+ to a) (fetch 2 (+ k a))) (list 4 (+ to b) (fetch 2 (+ k b))))))))))))

(defun attention ()
  "A group a query head of a token, which sees the tokens before it and itself.  Up to 256 numbers a head."
  (let* ((i (thread)) (hd (constant 0)) (h (group)) (n (+ (constant 3) (group 1))) (row (* (constant 2) hd)) (head (+ (* (group 1) (* (constant 1) (constant 2))) h))
         (q (* head hd)) (scores (* head (constant 4))) (rounds (rounds n i 256)) (fours (shift-right hd 2))
         (k (* hd (first (repeat (constant 2) '(0) (lambda (g mine) (list (choose (>= h (* (+ g 1) (constant 1))) (+ g 1) mine))))))))       ; H over the heads a key head
    (keep i (first (repeat rounds '(-3.4e38)
                           (lambda (r most)
                             (let* ((p (+ i (* 256 r))) (key (+ (* p row) k))
                                    (s (* (uniform 1 5) (first (repeat fours '(0.0) (lambda (j s) (list (+ s (dot (fetch-four 1 (+ key (* 4 j))) (fetch-four 0 (+ q (* 4 j))))))))))))
                               (store 4 (+ scores p) s)
                               (list (max most s)))))))
    (let ((most (halve 256 #'max)))
      (keep (+ 256 i) (first (repeat rounds '(0.0)
                                     (lambda (r sum) (let* ((p (+ scores i (* 256 r))) (e (exponential (- (fetch 4 p) most)))) (store 4 p e) (list (+ sum e))))))))
    (barrier 512)
    (keep i (kept (+ 256 i)))
    ;; the values' sums, four numbers of the head a thread: as often as the group has threads for all of them, that often
    ;; the tokens are parted
    (flet ((over (a b) (to-integer (/ (+ (to-float a) 0.5) (to-float b)))))
      (let* ((by (/ 1.0 (halve 256 #'+))) (parts (over 256 fours)) (part (over i fours)) (four (- i (* part fours)))
             (sums (repeat (choose (< part parts) (over (+ (- n part) (- parts 1)) parts) 0) '(0.0 0.0 0.0 0.0)
                           (lambda (r &rest sums)
                             (let* ((p (+ part (* parts r))) (e (fetch 4 (+ scores p))))
                               (loop for sum in sums for v in (fetch-four 2 (+ (* p row) k (* 4 four))) collect (+ sum (* e v))))))))
        (loop for sum in sums for j from 0 do (keep (+ i (cl:+ 512 (cl:* 256 j))) sum))
        (barrier 1536)
        (only-when (< i hd))
        (let ((from (+ 512 (shift-right i 2) (* 256 (both-bits i 3)))))
          (store 3 (+ q i) (* by (first (repeat parts '(0.0) (lambda (part sum) (list (+ sum (kept (+ from (* part fours)))))))))))))))

(defun swiglu ()
  (let ((i (place 64)))
    (only-when (< i (constant 0)))
    (let ((x (fetch 0 i))) (store 0 i (* (/ x (+ 1.0 (exponential (- x)))) (fetch 1 i))))))

(defun add ()
  (let ((i (place 64)))
    (only-when (< i (constant 0)))
    (store 0 i (+ (fetch 0 i) (fetch 1 i)))))

(defparameter *dense-kernels*
  '(("repack_q8" (64 1 1) . repack-q8) ("embed_q8" (64 1 1) . embed-q8) ("rmsnorm" (256 1 1) . rmsnorm) ("quantize_q8" (64 1 1) . quantize-q8)
    ("matmul_q8" (64 1 1) . tall-product-q8) ("matvec_q8" (64 1 1) . tall-product-q8) ("narrow_q8" (256 1 1) . narrow-product-q8) ("rope_store" (64 1 1) . rope-store) ("attention" (256 1 1) . attention)
    ("swiglu" (64 1 1) . swiglu) ("add" (64 1 1) . add)))
