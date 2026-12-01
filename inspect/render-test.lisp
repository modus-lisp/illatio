;;;; render-test.lisp — our chat template renders what llama.cpp renders.
;;;
;;;   $LISP --dynamic-space-size 4096 --non-interactive --load inspect/render-test.lisp
;;;
;;; vectors/render/NAME.request.json is a chat-completions request;
;;; NAME.expected is llama-server's /apply-template output for it (Qwen2.5's
;;; template; vectors/render-qwen3/ the same for Qwen3's, render-qwen35/ for
;;; Qwen3.5's, whose tool calls are XML).  One
;;; space is one token, so the bar is byte equality.  Parsing tool calls back
;;; out of a reply needs no model: inspect/offline-test.lisp, in bin/test.

(load (merge-pathnames "load.lisp" (or *load-truename* *default-pathname-defaults*)))
(in-package #:illatio)

(defvar *here* (make-pathname :name nil :type nil :defaults *load-truename*))
(defvar *failures* 0)
(defun check (ok what)
  (format t "~&  ~:[FAIL~;ok  ~] ~A~%" ok what)
  (unless ok (incf *failures*)))

(defun slurp (path)
  (with-open-file (s path :external-format :utf-8)
    (let ((str (make-string (file-length s))))
      (subseq str 0 (read-sequence str s)))))

;; Only the template text is needed, not the weights.
(defvar *m* (%make-model :gguf (read-gguf (or (uiop:getenv "ILLATIO_TEST_MODEL")
                                              (merge-pathnames "models/qwen2.5-0.5b-instruct-q8_0.gguf"
                                                               (user-homedir-pathname))))
                         :name "test"))

(defun check-renderings (m dir names)
  (dolist (name names)
    (let* ((req (json-simple:parse (slurp (merge-pathnames (format nil "vectors/~A/~A.request.json" dir name) *here*))))
           (want (slurp (merge-pathnames (format nil "vectors/~A/~A.expected" dir name) *here*)))
           (got (render-chat m (jget req "messages") (jget req "tools") :thinking (model-thinking m req))))
      (check (string= got want)
             (format nil "~A/~A: rendering = llama.cpp's~@[ (first difference at ~D)~]" dir name (mismatch got want))))))

(check-renderings *m* "render" '("plain" "tools"))

;; Qwen3's template, when its model is here (~/models, or $ILLATIO_TEST_QWEN3)
(let ((q3 (or (uiop:getenv "ILLATIO_TEST_QWEN3")
              (namestring (merge-pathnames "models/qwen3-4b-instruct-2507-q8_0.gguf" (user-homedir-pathname))))))
  (if (probe-file q3)
      (check-renderings (%make-model :gguf (read-gguf q3) :name "qwen3") "render-qwen3"
                        '("plain" "system" "tools-nosys" "tools-sys" "multistep"
                          "think" "think-mid" "after-tool-final"))
      (format t "~&  skip Qwen3 renderings: no model at ~A~%" q3)))

;; Qwen3.5's template, when its model is here (~/models, or $ILLATIO_TEST_QWEN35)
(let ((q35 (or (uiop:getenv "ILLATIO_TEST_QWEN35")
               (namestring (merge-pathnames "models/qwen3.5-4b-q4_k_m.gguf" (user-homedir-pathname))))))
  (if (probe-file q35)
      (check-renderings (%make-model :gguf (read-gguf q35) :name "qwen35" :arch "qwen35") "render-qwen35"
                        '("plain" "tools" "nothink"))
      (format t "~&  skip Qwen3.5 renderings: no model at ~A~%" q35)))

(format t "~&~:[ok~;~:*~D failures~]~%" (and (plusp *failures*) *failures*))
(uiop:quit (if (zerop *failures*) 0 1))
