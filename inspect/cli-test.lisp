;;;; inspect/cli-test.lisp — bin/illatio's and bin/illatio-server's arguments, in the image.
;;;;
;;;; Calls ILLATIO.CLI:MAIN and SERVER-MAIN the way the bin/ files do, minus the
;;;; process.  Every case here returns before a model is loaded.

(defpackage #:illatio.cli-test (:use #:cl) (:export #:run))
(in-package #:illatio.cli-test)

(defun call (fn &rest args)
  "FN on ARGS => (values exit-code stdout stderr)."
  (let* ((err (make-string-output-stream))
         (code nil)
         (out (with-output-to-string (*standard-output*)
                (let ((*error-output* err)) (setf code (funcall fn args))))))
    (values code out (get-output-stream-string err))))

(defun run ()
  (let ((fails 0))
    (flet ((check (name ok) (format t "  ~:[FAIL~;ok  ~]  ~a~%" ok name) (unless ok (incf fails))))
      (format t "~&=== illatio commands ===~%")
      (loop for (fn name) in '((illatio.cli:main "illatio") (illatio.cli:server-main "illatio-server"))
            for usage = (format nil "usage: ~a" name)
            do (dolist (flag '("--help" "-h"))
                 (multiple-value-bind (code out err) (call fn flag)
                   (check (format nil "~a ~a: usage on stdout, exit 0" name flag)
                          (and (eql code 0) (eql 0 (search usage out)) (search "LISP" out) (string= err "")))))
               (multiple-value-bind (code out err) (call fn "--no-such-flag")
                 (check (format nil "~a --no-such-flag: one line and usage on stderr, exit 2" name)
                        (and (eql code 2) (string= out "")
                             (eql 0 (search (format nil "~a: unknown flag --no-such-flag~%~%~a" name usage) err)))))
               (multiple-value-bind (code) (call fn "-n" "lots")
                 (check (format nil "~a -n lots: exit 2" name) (eql code 2)))
               (multiple-value-bind (code) (call fn "--ctx")
                 (check (format nil "~a --ctx with no value: exit 2" name) (eql code 2))))
      (multiple-value-bind (code out err) (call 'illatio.cli:main)
        (check "illatio with nothing to do: usage on stderr, exit 2"
               (and (eql code 2) (string= out "") (search "usage: illatio" err))))
      (multiple-value-bind (code) (call 'illatio.cli:server-main "some" "text")
        (check "illatio-server with text: exit 2" (eql code 2)))
      (multiple-value-bind (code out err) (call 'illatio.cli:main "-m" "/nonexistent/model.gguf" "hello")
        (check "a missing model: one message, no usage, exit 1"
               (and (eql code 1) (string= out "") (search "no model at /nonexistent/model.gguf" err)
                    (not (search "usage:" err))))))
    (when (plusp fails) (error "illatio commands: ~d failures" fails))
    t))
