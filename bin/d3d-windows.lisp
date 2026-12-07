;;;; d3d-windows.lisp -- a model on Direct3D 11 (illatio/d3d), on Windows, run by modus.exe from a workspace that
;;;; holds illatio and vessel (and the repos vessel's Windows host loads: seal, natrium, cl-transport, modus):
;;;;
;;;;   set ILLATIO_MODEL=C:\models\qwen05.gguf
;;;;   modus.exe --script illatio\bin\d3d-windows.lisp
;;;;
;;;; ILLATIO_PROMPT (else "The capital of France is") is completed greedily, ILLATIO_TOKENS (else 16) tokens; it prints
;;;; the text and the ids.  VESSEL_WORKSPACE names the workspace; else it is the directory above illatio.

(defvar *workspace*
  (let ((w (modus-int::%cli-getenv "VESSEL_WORKSPACE")))
    (if (and w (> (length w) 0))
        (if (member (char w (1- (length w))) '(#\/ #\\)) w (concatenate 'string w "/"))
        (namestring (merge-pathnames "../../" (make-pathname :name nil :type nil :defaults *load-truename*))))))
(defun workspace-file (rel) (concatenate 'string *workspace* rel))
(defun env (name default)
  (let ((v (modus-int::%cli-getenv name))) (if (and v (plusp (length v))) v default)))

;; vessel's Windows host and kiln-gpu, without a window (as vessel's compute-windows-test.lisp)
(dolist (repo '("seal" "natrium" "cl-transport" "modus" "illatio"))
  (push (workspace-file (concatenate 'string repo "/")) asdf:*central-registry*))
(asdf:load-system "seal")
(defvar *kiln-frame-hooks* nil)
(defvar *term-cursor* (make-array 8 :element-type '(unsigned-byte 8) :initial-element 0))
(defun decode-ptr-addr ()
  (+ (modus-int::%gc-word-of *term-cursor* (modus-int::%conv-addr #x100050A0)) 7))
(load (workspace-file "modus/net/term.lisp"))
(load (workspace-file "vessel/src/win-host.lisp"))
(vessel-windows:host-init)
(load (workspace-file "vessel/src/ios-swift.lisp"))
(vessel-windows:install-bridge)
(load (workspace-file "vessel/src/gpu.lisp"))

(handler-bind ((warning #'muffle-warning)) (asdf:load-system "illatio/d3d"))

(let* ((t0 (get-internal-real-time))
       (m (illatio::load-model-d3d (env "ILLATIO_MODEL" "C:/models/qwen05.gguf"))))
  (format t "~&illatio: model on the GPU in ~,1fs~%" (/ (- (get-internal-real-time) t0) internal-time-units-per-second))
  (setf t0 (get-internal-real-time))
  (multiple-value-bind (text ids)
      (illatio::complete m (env "ILLATIO_PROMPT" "The capital of France is")
                         :max-tokens (parse-integer (env "ILLATIO_TOKENS" "16")))
    (format t "~&~s~%ids ~s~%~,1fs~%" text ids (/ (- (get-internal-real-time) t0) internal-time-units-per-second))))
