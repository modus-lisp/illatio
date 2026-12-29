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
;;; Q4_0's block is 16 bytes, which are laid as a half of Q8_0's: a tile has one half.
(defun tiled (blocks row block half &optional (halves 2))
  "Where the 16 bytes HALF, of HALVES, of BLOCK in ROW are, and the block's scale: in words.  BLOCKS a row has."
  (let* ((fours (shift-right (+ blocks 3) 2)) (tile (* (shift-right row 5) fours)) (four (+ tile (shift-right block 2)))
         (thread (+ (both-bits row 28) (both-bits block 3))))
    (list (+ (* (cl:* 512 halves) four) (* 512 half) (* 128 (both-bits row 3)) (* 4 thread))
          (+ (* 128 four) (* 4 thread) (both-bits row 3)))))

(defun file-word (at)
  "The four bytes of buffer 0 from byte AT."
  (let ((w (shift-right at 2)) (s (* 8 (both-bits at 3))))
    (either-bits (shift-right (fetch-whole 0 w) s) (shift-left (shift-left (fetch-whole 0 (+ w 1)) 1) (- 31 s)))))

(defun repacked (function)
  "A thread a block of 32 numbers, a matrix of constant 0 blocks, constant 1 a row, tiled into bytes (1) and scales (2):
FUNCTION answers the scale of its block, from the file's (0), and a list of the words of each half."
  (let* ((b (+ (* 64 (+ (* 32768 (group 1)) (group))) (thread))) (blocks (constant 1)))
    (only-when (< b (constant 0)))
    (destructuring-bind (scale halves) (funcall function b)
      (let* ((row (to-integer (/ (+ (to-float b) 0.5) (to-float blocks)))) (block (- b (* row blocks))) (n (length halves)))
        (store 2 (second (tiled blocks row block 0 n)) scale)
        (loop for words in halves for half from 0 do (store 1 (first (tiled blocks row block half n)) words))))))

(defun repack-q8 ()
  "The file's blocks are 34 bytes: a scale in half precision, 32 bytes."
  (repacked (lambda (b)
              (let ((from (* 34 b)))
                (list (from-half (both-bits (file-word from) #xFFFF))
                      (loop for half below 2 collect (loop for j below 4 collect (file-word (+ from (cl:+ 2 (cl:* 16 half) (cl:* 4 j)))))))))))

(defun repack-q4 ()
  "The file's blocks are 18 bytes: a scale in half precision, 16 bytes, each a number from the block's first half and,
above it, one from its second: 0 to 15 for -8 to 7."
  (repacked (lambda (b)
              (let ((from (* 18 b)))
                (list (from-half (both-bits (file-word from) #xFFFF)) (list (loop for j below 4 collect (file-word (+ from (cl:+ 2 (cl:* 4 j)))))))))))

(defun repack-q6k ()
  "Q6_K to Q8_0, each block's greatest number 127: K-quants are for the matrices a file has few of (a Q4_0 file's output).
The file's blocks are 210 bytes for 256 numbers: 128 bytes of low four bits, 64 of high two, 16 scales, a scale of all."
  (repacked (lambda (b)
              (let* ((from (* 210 (shift-right b 3))) (part (both-bits b 3)) (far (shift-right (both-bits b 4) 2))
                     (low (+ from (+ (* 64 far) (* 32 (both-bits part 1))))) (high (+ from (+ 128 (* 32 far))))
                     (all (from-half (both-bits (file-word (+ from 208)) #xFFFF))) (scales (file-word (+ from (+ 192 (* 2 (both-bits b 7))))))
                     (x (loop for j below 8
                              for l = (shift-right (file-word (+ low (cl:* 4 j))) (* 2 (both-bits part 2))) for h = (shift-right (file-word (+ high (cl:* 4 j))) (* 2 part))
                              for scale = (to-float (signed-byte-of scales (cl:floor j 4)))
                              append (loop for k below 4 for q = (either-bits (bits-of l (cl:* 8 k) 4) (shift-left (bits-of h (cl:* 8 k) 2) 4))
                                           collect (* scale (- (to-float q) 32.0)))))
                     (most (/ (reduce #'max (mapcar #'abs x)) 127.0)) (by (choose (is most 0.0) 0.0 (/ 1.0 most))))
                (list (* all most) (loop for half below 2 collect (loop for j below 4 collect (bytes-of (subseq x (cl:+ (cl:* 16 half) (cl:* 4 j)) (cl:+ 4 (cl:* 16 half) (cl:* 4 j))) by))))))))

(defun bytes-of (four by)
  "A word of the FOUR numbers times BY, to the nearest."
  (reduce #'either-bits (loop for v in four for k from 0 collect (shift-left (both-bits (nearest (* v by)) 255) (cl:* 8 k)))))

(defun embed-q8 ()
  (let* ((i (place 64)) (columns (constant 1)))
    (only-when (< i columns))
    (destructuring-bind (at scale) (tiled (shift-right columns 5) (constant 0) (shift-right i 5) (both-bits (shift-right i 4) 1))
      (store 2 (+ (constant 2) i) (* (to-float (signed-byte-of (fetch-whole 0 (+ at (both-bits (shift-right i 2) 3))) (both-bits i 3))) (fetch 1 scale))))))

(defun embed-q4 ()
  (let* ((i (place 64)) (columns (constant 1)))
    (only-when (< i columns))
    (destructuring-bind (at scale) (tiled (shift-right columns 5) (constant 0) (shift-right i 5) 0 1)
      (let ((bits (shift-right (fetch-whole 0 (+ at (both-bits (shift-right i 2) 3))) (+ (* 8 (both-bits i 3)) (shift-right (both-bits i 16) 2)))))
        (store 2 (+ (constant 2) i) (* (- (to-float (both-bits bits 15)) 8.0) (fetch 1 scale)))))))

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
           (words (loop for rest on x by #'cddddr collect (bytes-of (subseq rest 0 4) by))))
      (store 2 b (from-half (to-half d)))
      (store 1 (* 8 b) words))))

(defun bytes-as-floats (word)
  "The four signed bytes of WORD as floats, the second and the fourth 256 times too big: with a sign's bit turned a byte
   is its value and 128, and in the lower end of a float's fraction a number.  Masks and additions, where taking the
   bytes out and converting them would be the card's slow instructions."
  (let* ((word (differing-bits word #x80808080)) (high (shift-right word 16)))
    (flet ((one (w mask off) (- (as-float (either-bits (both-bits w mask) #x4B000000)) (cl:+ 8388608.0 off))))
      (list (one word #xFF 128.0) (one word #xFF00 32768.0) (one high #xFF 128.0) (one high #xFF00 32768.0)))))

(defun bytes-as-factors (word &optional (by 1.0))
  "BYTES-AS-FLOATS of WORD times BY, with what it and the bytes they are multiplied with are too big by taken off."
  (mapcar (lambda (x f) (* x (cl:* f by))) (bytes-as-floats word) (list 1.0 (cl:/ 1.0 65536.0) 1.0 (cl:/ 1.0 65536.0))))

(defun nibbles-as-floats (word above)
  "The four numbers of Q4_0 in the lower halves of WORD's bytes, or in the upper halves when ABOVE, and those 16 times too
big; the second and the fourth 256 times too big, as BYTES-AS-FLOATS has them."
  (let ((high (shift-right word 16)) (n (if above 16 1)))
    (flet ((one (w n) (- (as-float (either-bits (both-bits w (cl:* 15 n)) #x4B000000)) (cl:+ 8388608.0 (cl:* 8.0 n)))))
      (list (one word n) (one word (cl:* 256 n)) (one high n) (one high (cl:* 256 n))))))

(defun block-by-block-q8 (x w)
  "The products of the 32 bytes from word X of buffer 2 and those of four rows' blocks, their first halves 128 words
apart from W of buffer 0, the second halves 512 on.  In two halves: so many registers there are."
  (repeat 2 '(0.0 0.0 0.0 0.0)
          (lambda (half &rest alls)
            (let ((x (mapcar #'bytes-as-factors (fetch-four 2 (+ x (* 4 half)) t))) (w (+ w (* 512 half))))
              (loop for all in alls for r from 0
                    collect (loop for word in (fetch-four 0 (+ w (cl:* 128 r)) t) for x in x
                                  do (loop for w in (bytes-as-floats word) for x in x do (setq all (+ all (* w x))))
                                  finally (return all)))))))

(defparameter *whole-blocks* nil "Multiply Q4_0's blocks whole: 68 registers, more than a Kepler card has.")

(defun block-by-block-q4 (x w)
  "The same for blocks of Q4_0, whose 16 bytes have a number of each half: read twice, or taken whole."
  (flet ((rows (x alls numbers)
           "ALLS and the products of X, a list of factors for each of a row's four words, and of the NUMBERS in those words."
           (loop for all in alls for r from 0
                 collect (loop for word in (fetch-four 0 (+ w (cl:* 128 r)) t) for x in x
                               do (loop for w in (funcall numbers word) for x in x do (setq all (+ all (* w x))))
                               finally (return all)))))
    (if *whole-blocks*
        (rows (mapcar (lambda (low high) (append (bytes-as-factors low) (bytes-as-factors high (cl:/ 1.0 16.0)))) (fetch-four 2 x t) (fetch-four 2 (+ x 4) t))
              '(0.0 0.0 0.0 0.0) (lambda (word) (append (nibbles-as-floats word nil) (nibbles-as-floats word t))))
        (repeat 2 '(0.0 0.0 0.0 0.0)
                (lambda (half &rest alls)
                  (rows (mapcar #'bytes-as-factors (fetch-four 2 (+ x (* 4 half)) t)) alls (lambda (word) (nibbles-as-floats (shift-right word (* 4 half)) nil))))))))

(defun product (rows-a-group parts halves)
  "ROWS-A-GROUP (32 or 64) rows a group, a token a column of groups.  A thread has four rows, and of their blocks one of
every four times PARTS (a power of two): most of the time a thread waits for memory, and a matrix of few rows has work
for the threads the card holds only when a row is many threads'.  HALVES of 16 bytes a block has: 2 is Q8_0, 1 Q4_0."
  (let* ((i (thread)) (threads (cl:* rows-a-group parts)) (lane (both-bits i 3)) (token (group 1)) (rows (constant 0)) (blocks (constant 1)) (flags (constant 2))
         (own (both-bits i (cl:- rows-a-group 4))) (part (shift-right i (cl:1- (integer-length rows-a-group)))) (row (+ (* rows-a-group (group)) own)) (first (+ (* 4 part) lane)))
    (destructuring-bind (w scales) (tiled blocks row lane 0 halves)
      (let ((sums (repeat (choose (< row rows) (rounds blocks first (cl:* 4 parts)) 0) '(0.0 0.0 0.0 0.0)
                          (lambda (k &rest sums)
                            (let* ((at (+ (* token blocks) first (* (cl:* 4 parts) k))) (scale (fetch 3 at)) (k (+ part (* parts k)))
                                   (alls (if (cl:= halves 2) (block-by-block-q8 (* 8 at) (+ w (* 1024 k))) (block-by-block-q4 (* 8 at) (+ w (* 512 k))))))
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
(defun tall-product-q8 () (product 64 1 2))
(defun tall-product-q4 () (product 64 1 1))
(defun narrow-product-q4 () (product 64 4 1))
(defun narrow-product-q8 () (product 64 4 2))      ; 3 times as fast for 896 rows of 4864, 1.2 times slower for 4864 of 896

;;; Many tokens at a time, for a card that adds up the products of four pairs of bytes in one instruction.  A group is
;;; 32 rows and 8 tokens: four times 32 threads, each 32 with two of the tokens, a thread four rows and every fourth
;;; block of theirs.  With more tokens a thread it needs more registers, and fewer threads are there to wait for memory
;;; beside each other: an RTX 4060 does 7.2 million million products a second so, 6.2 with four tokens a thread.  The
;;; tokens' numbers lie so that what the 32 threads read of a token at once is 128 bytes in a row (TOKENS-TILED).
(defun tokens-tiled (blocks token block)
  "Where BLOCK of TOKEN's activations starts, and its scale: in words.  BLOCKS a token has."
  (let ((four (+ (* (shift-right token 5) (shift-right (+ blocks 3) 2)) (shift-right block 2))) (among (both-bits token 31)) (block (both-bits block 3)))
    (list (+ (* 1024 four) (+ (* 32 among) (* 8 block))) (+ (* 128 four) (+ (* 4 among) block)))))

(defun quantize-tokens ()
  "QUANTIZE-Q8 for TOKENS-TILED: a token a column of groups, constant 0 blocks each."
  (let ((block (place 64)) (token (group 1)) (blocks (constant 0)))
    (only-when (< block blocks))
    (let* ((x (fetch 0 (* 32 (+ (* token blocks) block)) 32)) (d (/ (reduce #'max (mapcar #'abs x)) 127.0)) (by (choose (is d 0.0) 0.0 (/ 1.0 d)))
           (words (loop for rest on x by #'cddddr collect (bytes-of (subseq rest 0 4) by))))
      (destructuring-bind (at scale) (tokens-tiled blocks token block)
        (store 2 scale (from-half (to-half d)))
        (store 1 at words)))))

(defconstant +float-of-sum+ #x4B400000 "Added to a whole number, up to 2^22 either way, it makes the bits of a float that much more than 1.5 * 2^23.")

(defun product-of-tokens (halves &optional (each 2) (sets 4))
  "W X for the tokens QUANTIZE-TOKENS left; constants as PRODUCT has them, and the sixth, how many tokens.  Groups go
along the tokens first: those that want the same of the matrix are about at the same time.  A thread has EACH tokens,
SETS times 32 threads are a group: both powers of two, and EACH times SETS 32 at most."
  (as-written)
  (let* ((threads (cl:* 32 sets)) (across (cl:* each sets)) (i (thread)) (lane (both-bits i 3)) (own (both-bits i 28)) (set (shift-right i 5))
         (rows (constant 0)) (blocks (constant 1)) (flags (constant 2)) (row (+ (* 32 (group 1)) own)) (token (+ (* across (group)) (* each set))))
    (destructuring-bind (w scales) (tiled blocks row lane 0 halves)
      (destructuring-bind (x factors) (tokens-tiled blocks token lane)
        (let ((sums (repeat (rounds blocks lane 4) (loop repeat (cl:* 4 each) collect 0.0)
                            (lambda (k &rest sums)
                              (let* ((w (+ w (* (cl:* 512 halves) k))) (x (+ x (* 1024 k))) (factors (+ factors (* 128 k)))
                                     (matrix (loop for r below 4 collect (loop for half below halves append (fetch-four 0 (+ w (cl:+ (cl:* 512 half) (cl:* 128 r))) t))))
                                     (ds (fetch-four 1 (+ scales (* 128 k))))
                                     (xs (loop for token below each collect (append (fetch-four 2 (+ x (cl:* 32 token)) t) (fetch-four 2 (+ x (cl:+ 4 (cl:* 32 token))) t))))
                                     (d (loop for token below each collect (fetch 3 (+ factors (cl:* 4 token))))))
                                ;; a number of four bits less 8, in the upper half of a byte: 16 times as much, and signed
                                (when (cl:= halves 1)
                                  (setq matrix (loop for words in matrix for v = (mapcar (lambda (v) (differing-bits v #x88888888)) words)
                                                     collect (append (mapcar (lambda (v) (both-bits (shift-left v 4) #xF0F0F0F0)) v) (mapcar (lambda (v) (both-bits v #xF0F0F0F0)) v)))))
                                (loop for x in xs for d in d
                                      append (let ((alls (list +float-of-sum+ +float-of-sum+ +float-of-sum+ +float-of-sum+)))
                                               (loop for b in x for j from 0 do (setq alls (loop for all in alls for words in matrix collect (byte-products (nth j words) b all))))
                                               (loop for all in alls for dw in ds collect (+ (pop sums) (* (- (as-float all) 12582912.0) (* d dw)))))))))))
          (loop for sum in sums for k from 0 do (keep (+ i (cl:* threads k)) sum)))))
    (barrier (cl:* 4 each threads))
    ;; and EACH sums a thread: of a row four threads have a part
    (let* ((all (* each i)) (among (shift-right all 5)) (token (+ (* across (group)) among)) (out (+ (constant 3) (* token (constant 4))))
           (from (+ (* 32 (shift-right among (cl:1- (integer-length each)))) (* (cl:* 4 threads) (both-bits among (cl:1- each))))))
      (only-when (< token (constant 5)))
      (loop for e below each
            do (let* ((r (+ (both-bits all 31) e)) (row (+ (* 32 (group 1)) r)) (there (< row rows)) (to (+ out (choose there row 0)))
                      (at (+ from (+ (both-bits r 28) (* threads (both-bits r 3)))))
                      (y (+ (+ (kept at) (kept (+ at 1))) (+ (kept (+ at 2)) (kept (+ at 3))))))
                 (when (cl:= halves 1) (setq y (* y 0.0625)))
                 (setq y (when-set (is (both-bits flags 1) 1) y (lambda (y) (+ y (fetch 5 (+ (constant 3) (choose there row 0))))))
                       y (when-set (is (both-bits flags 2) 2) y (lambda (y) (+ y (fetch 4 to)))))
                 (store 4 to y there))))))
(defun product-of-tokens-q8 () (product-of-tokens 2))
(defun product-of-tokens-q4 () (product-of-tokens 1))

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
  '(("repack_q8" (64 1 1) . repack-q8) ("repack_q4" (64 1 1) . repack-q4) ("repack_q6k" (64 1 1) . repack-q6k) ("embed_q4" (64 1 1) . embed-q4)
    ("matmul_q4" (64 1 1) . tall-product-q4) ("matvec_q4" (64 1 1) . tall-product-q4) ("narrow_q4" (256 1 1) . narrow-product-q4)
     ("embed_q8" (64 1 1) . embed-q8) ("rmsnorm" (256 1 1) . rmsnorm) ("quantize_q8" (64 1 1) . quantize-q8)
    ("matmul_q8" (64 1 1) . tall-product-q8) ("matvec_q8" (64 1 1) . tall-product-q8) ("narrow_q8" (256 1 1) . narrow-product-q8) ("rope_store" (64 1 1) . rope-store) ("attention" (256 1 1) . attention)
    ("tokens_quantize" (64 1 1) . quantize-tokens) ("tokens_q4" (128 1 1) . product-of-tokens-q4) ("tokens_q8" (128 1 1) . product-of-tokens-q8)       ; a card with BYTE-PRODUCTS
    ("swiglu" (64 1 1) . swiglu) ("add" (64 1 1) . add)))
