;;;; illatio.asd

;;; src/avx2.lisp loads its weights through sb-simd's SAP loads (U8.32-SAP-REF ...),
;;; which SBCL has from 2.6.8 on.  On an older SBCL it is left out: nothing calls it
;;; unless *DS4F-CPU-EXPERTS* puts DeepSeek's routed experts on the CPUs, beside CUDA
;;; (off by default; D4-MAKE-CPU says so when they are asked for and it is missing).
;;; The feature says this SBCL can compile it, not that the CPU runs AVX2: loading it
;;; executes no AVX2 instruction, so a runner without AVX2 loads illatio all the same.
#+(and sbcl x86-64)
(when (and (ignore-errors (require :sb-simd) t)
           (find-package "SB-SIMD-AVX2")
           (eq :external (nth-value 1 (find-symbol "U8.32-SAP-REF" "SB-SIMD-AVX2"))))
  (pushnew :illatio-avx2 *features*))

(defsystem "illatio"
  :description "Language-model inference in pure Common Lisp: GGUF weights,
                quantized CPU and Metal kernels, BPE tokenizer, sampler,
                DeepSeek V4 Flash streamed from the SSD."
  :version "0.0.1"
  :author "ynniv"
  :license "MIT"
  :depends-on ()
  :serial t
  :components
  ((:module "src"
    :serial t
    :components
    ((:file "packages")
     (:file "half")        ; binary16 <-> single, bit for bit
     (:file "gguf")        ; the container: metadata + tensor directory
     (:file "pool")        ; worker threads, one job at a time
     (:file "neon-sbcl" :if-feature (:and :sbcl :arm64)) ; SDOT kernels (VOPs)
     (:file "neon-modus" :if-feature :modus)             ; the same kernel on modus's %vi lanes
     (:file "tensor")      ; Q8_0 weights and the quantized matvec
     (:file "kquant")      ; Q4_K / Q6_K weights against Q8_K activations
     (:file "iquant")      ; IQ2_XXS / Q2_K (DeepSeek V4 Flash's experts), read in the file
     (:file "unicode-data") ; letter/number/space ranges, generated from SBCL's tables
     (:file "tokenizer")   ; byte-level BPE
     (:file "steer")       ; directional steering: a direction per layer projected out (ds4's)
     (:file "model")       ; the forward pass
     (:file "batch")       ; prefill: three tokens per multiply
     (:file "qwen35")      ; Qwen3.5's hybrid layers: gated delta net, gated attention
     (:file "metal" :if-feature (:and :sbcl :darwin))        ; the GPU, through the Objective-C runtime
     (:file "metal-qwen35" :if-feature (:and :sbcl :darwin)) ; qwen35 on it (kernels: src/metal/)
     (:file "metal-dense" :if-feature (:and :sbcl :darwin))  ; the dense models on it, Q8_0
     (:file "cuda" :if-feature (:and :sbcl :linux))       ; NVIDIA GPUs: the driver API and NVRTC
     (:file "cuda-dense" :if-feature (:and :sbcl :linux)) ; qwen2/qwen3/llama on them (kernels: src/cuda/)
     (:file "cuda-qwen35" :if-feature (:and :sbcl :linux)) ; qwen35 on them
     (:file "generate")    ; sampling, prompt reuse, streaming text
     (:file "image")       ; pictures resized and cut into a vision encoder's patches; their tokens
     (:file "ds4f")        ; DeepSeek V4 Flash (deepseek4), ported from ds4.c
     (:file "ds41f")       ; DeepSeek V4.1 Flash (deepseek41): V4's pieces, ds4's V4.1 graph
     (:file "glm53")       ; GLM-5.3 Flash (glm5-next): V4's HC and experts, KDA and DSA layers
     (:file "inkling2")    ; Inkling 2 Mini: looped, attention residuals, NVFP4/MXFP8 experts, from its docs
     (:file "metal-inkling2" :if-feature (:and :sbcl :darwin)) ; it on the GPU (kernels: src/metal/inkling2.metal)
     (:file "ds4f-kv")      ; its state saved: a long prompt prefilled once
     (:file "ds4f-hotlist") ; its most used experts (ds4's profile)
     (:file "ds41f-hotlist") ; V4.1's (illatio's own profile)
     (:file "glm53-hotlist") ; GLM-5.3's (illatio's own profile)
     (:file "avx2" :if-feature :illatio-avx2) ; its experts' row dots as AVX2
     (:file "cuda-ds4f" :if-feature (:and :sbcl :linux)) ; its decode on an NVIDIA GPU, experts in host memory
     (:file "cuda-ds4f-prefill" :if-feature (:and :sbcl :linux)) ; its prefill there, layer-major
     (:file "cuda-ds4f-spec" :if-feature (:and :sbcl :linux)) ; its speculative steps there
     (:file "cuda-ds41f" :if-feature (:and :sbcl :linux)) ; V4.1's decode there
     (:file "cuda-ds41f-prefill" :if-feature (:and :sbcl :linux)) ; and its prefill, layer-major
     (:file "cuda-vision" :if-feature (:and :sbcl :linux)) ; V4.1's vision encoder there (kernels: src/cuda/vision.cu)
     (:file "cuda-glm53" :if-feature (:and :sbcl :linux)) ; GLM-5.3's decode there
     (:file "metal-ds4f" :if-feature (:and :sbcl :darwin)) ; it on the GPU: prefill, decode's experts
     (:file "metal-ds4f-decode" :if-feature (:and :sbcl :darwin)) ; a token's every layer on it
     (:file "metal-ds4f-prefill" :if-feature (:and :sbcl :darwin)) ; a prefill chunk's
     (:file "ds4f-spec" :if-feature (:and :sbcl (:or :darwin :linux))))))  ; a few tokens a step, guessed from the context
  :in-order-to ((test-op (test-op "illatio/test"))))

(defsystem "illatio/d3d"
  :description "The dense models (qwen2, qwen3, llama; Q8_0) on Direct3D 11, through vessel's kiln-gpu: load
                vessel's gpu.lisp (and its Windows host) first."
  :depends-on ("illatio")
  :components ((:module "src" :components ((:file "d3d-dense") (:static-file "d3d/dense.hlsl")))))

(defsystem "illatio/lisp-gpu"
  :description "illatio/d3d where vessel's kiln-gpu takes its kernels in Lisp: a Kepler card under Modus."
  :depends-on ("illatio/d3d")
  :components ((:module "src" :components ((:file "dense-kernels")))))

(defsystem "illatio/train"
  :description "Training: GPT-2's forward, backward and AdamW in f32, ported
                from llm.c's CPU reference."
  :depends-on ("illatio")
  :components ((:module "src" :serial t
                :components ((:file "gpt2-train")
                             (:file "stories")
                             (:file "corrupt")
                             (:file "metal-gpt2-train" :if-feature (:and :sbcl :darwin))
                             (:file "gpt2-pretrain" :if-feature (:and :sbcl :darwin))
                             (:file "nanogpt" :if-feature (:and :sbcl :darwin))
                             (:file "nanogpt-train" :if-feature (:and :sbcl :darwin))
                             (:file "ngpt-ablate" :if-feature (:and :sbcl :darwin))
                             (:file "judgment" :if-feature (:and :sbcl :darwin))))))

(defsystem "illatio/openai"
  :description "OpenAI chat completions computed in this image: chat templates
                rendered in Lisp, tool calls parsed out of the reply."
  :depends-on ("illatio" "json-simple" "pigment")   ; pigment: requests' pictures decoded
  :components ((:module "src" :components ((:file "openai")))))

(defsystem "illatio/server"
  :description "The OpenAI-compatible HTTP server: /v1/chat/completions
                (blocking and streamed), /v1/models, /health."
  :depends-on ("illatio/openai" "cl-transport/http-server")
  :components ((:module "src" :components ((:file "server")))))

(defsystem "illatio/cli"
  :description "bin/illatio and bin/illatio-server: complete, chat, serve, benchmark."
  :depends-on ("illatio/server")
  :components ((:module "src" :components ((:file "cli")))))

(defsystem "illatio/test"
  :description "The offline checks, in seconds, with no weights, GPU or network: binary16,
                the GGUF and safetensors readers, Q8_0 products, the BPE tokenizer, the
                sampler, tool calls out of a reply, the HTTP server, and the commands'
                arguments.  The checks against llama.cpp, ds4 and PyTorch need models
                and are run by hand (inspect/*-test.lisp; see the README)."
  :depends-on ("illatio/cli")
  :components ((:module "inspect"
                :serial t
                :components ((:file "offline-test")    ; the engine's pieces, synthetic data
                             (:file "server-test")     ; the HTTP face, without a model
                             (:file "cli-test"))))     ; the commands' arguments, in the image
  ;; Each RUN signals an error on a failure: test-op ignores what PERFORM returns.
  :perform (test-op (o c) (uiop:symbol-call :illatio.offline-test :run)
                          (uiop:symbol-call :illatio.server-test :run)
                          (uiop:symbol-call :illatio.cli-test :run)))
