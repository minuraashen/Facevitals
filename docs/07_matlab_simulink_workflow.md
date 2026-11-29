# 07 — MathWorks Engineering Workflow (MATLAB & Simulink)

Source: *From Starter Code to Your Own FaceVitals System — A Practical Engineering Workflow with MATLAB and Simulink* (Praful Pai, Liping Wang, MathWorks).

## Bare-bones MATLAB FaceVitals app (their demo)
A Live Script `FaceVitals_StartHere.m` (MATLAB R2026b) with `code/`, `docs/`, `PLAN.md`, `PROGRESS.md`, `README.md`, `RESEARCH.md`. It reuses a recorded video, host timestamps and a face tracker; starts with a rectangular face crop; later sections **compare GREEN, CHROM and POS**. No reference HR is available in their demo, so outputs are "experimental estimates rather than accuracy results". A `faceVitalsSetup` call checks toolboxes (ComputerVision, ImageProcessing, SignalProcessing, ImageAcquisition).

## Three possible starting points
| Start | Question | Action |
|---|---|---|
| Organizer starter code | "It runs. How can we understand and change it?" | Understand code, inspect outputs, improve subsystems |
| GitHub / Python model | "Found something promising. How to connect and test?" | Integrate into a larger model; connect outputs to shared evaluation |
| Own idea | "Our method looks better. How do we prove it?" | Prototype; test against a **repeatable baseline** |

Every team must answer: inputs/outputs of system & subsystems? What is the algorithm actually doing? When/where does it fail? Can it work as a live streaming system? Is the comparison fair and repeatable? Can it be deployed to real hardware?

**INSPECT → UNDERSTAND → EXPERIMENT → COMPARE → VALIDATE → STREAM → REALIZE**

## Suggested engineering workflow — validate each stage before adding deployment complexity
| Stage | Activities | Goal |
|---|---|---|
| **Offline algorithm** | Record/use existing video; extract & inspect ROIs; develop vitals algorithms; compare with reference; validate under different conditions | A repeatable baseline algorithm |
| **Streaming processing** | Process frames as they arrive; define buffers, state, output timing; convert floating → fixed-point and check output | Correct timing and state |
| **PIL (processor-in-the-loop)** | Run generated code on target hardware connected to PC; compare H/W outputs with simulation; measure execution time | Code and output equivalence |
| **Standalone H/W** | Run on target without host; check live input, latency, recovery behaviour | Independent H/W operation |

**Engineering principle:** use a common set of test cases; **advance only when the current stage passes.**

## Toolbox map
- **Image Acquisition Toolbox** — camera interfacing (`imageAcquisitionExplorer`)
- **Computer Vision Toolbox** — detect/track faces, **SAM, SAM2** (`faceDetector`)
- **Image Processing Toolbox** — colour spaces, skin masks, ROI (`colorThresholder`, `imageSegmenter`)
- **Deep Learning Toolbox** — design/train/test/**quantize** DNNs (`deepNetworkDesigner`, Experiment Manager)
- **Signal Processing Toolbox** — filtering & spectral analysis
- **Simulink + DSP System Toolbox** — stateful streaming
- **Deep Learning with Simulink** — blocks: Custom Python Model Predict, ONNX Model Predict, PyTorch Model Predict, TensorFlow Model Predict
- **Raspberry Pi Blockset** — camera I/O (Raspberry Pi Camera Video Capture block), live tuning; example "Face detection and tracking using Raspberry Pi" (incl. pan-tilt hat)
- **Embedded Coder** — code generation; **PIL** — compare target vs simulation
- "From Video Device" block (Color Device RGB_NTSC)

Organizer training "MATLAB toolkit" slide: Image Processing (`im2double`, `imadjust`, `imnoise`, `rgb2lab` (ITA), `imresize`, `imfilter`) · Computer Vision (`faceDetector`, KalmanFilter tracking, `vision.PointTracker`, `opticalFlowRAFT`, `insertShape`) · Signal Processing (`designfilt`, `filtfilt`, `detrend`, `pwelch`/`fft`, `findpeaks`) · MATLAB core (`VideoReader`, `VideoWriter`, `save`/`load` (.mat), `writematrix` (.csv), `corrcoef`).

## MATLAB ↔ Python interoperability
- Run Python in MATLAB: `py.`, `pyrun`, `pyrunfile`
- **MATLAB Engine API for Python** (run MATLAB from Python)
- Model I/O: import from TensorFlow, PyTorch, ONNX (check compatibility); reuse a working model and compare predictions.

## Step-by-step guidance from the slides
**Step 1 — Understand before you change.** Pipeline: 01 Video/Data → 02 Face+ROI → 03 Temporal data tracking → 04 Vital estimate algorithm → 05 Testing & evaluation → 06 Validation. Five questions: inputs/outputs? transformations? hidden assumptions? when do algorithms fail and why? what can I replace with my ideas? (Copilot prompt: "Explain this function… identify inputs, outputs, dimensions, assumptions. Do not modify the algorithm." — **always verify against the function, variable sizes, and an actual run**.)

**Step 2 — See what your algorithm sees.** "Incorrect outputs may start much earlier with issues in the data." Visualize every stage: video → face detection/tracking → skin segmentation ROI → compute vitals from RGB → observe signals in time & frequency → compare to reference. Suggested build: record, detect & crop faces, skin segmentation in **HSV or YCbCr**, **CHROM/POS**, compute HR, wrap as an app. *Run the app on one video; check ROI alignment, timing, HR against existing workflow.*

**Step 3 — Bring in your own idea without rebuilding everything.** Keep what works, replace what you want to investigate. Interactively inspect datasets + **augment via MATLAB simulations** (the constraint simulations). Options: end-to-end MATLAB pipeline; build/import/optimize neural nets (Deep Network Designer, Experiment Manager); keep your Python model and connect/evaluate with MATLAB.

**Extension Step 1 — Offline → streaming.** Streaming = process data incrementally, maintain state across frames/windows, update results without waiting for the full recording. Why: update HR as video arrives; live monitoring; explore **window length, update rate, latency trade-offs**. Pipeline: Video frames → Face/ROI (frame-by-frame) → RGB signals → **sliding window + rPPG/HR** (window-based) → HR display (periodic updates). *"Streaming is not just running an algorithm repeatedly; it means managing data, state, windows and timing."* Their Simulink model "Streaming FaceVitals: From Video to Heart Rate": `vid.avi` (480×640, 28.7 fps) → `detectFaceROI` (bbox, valid, startTime) → `greenFromBBox` (ROI green mean) → `greenToHR` → `annotateImage` → `calcFPS` → Video Viewer. Run on CPU or GPU (GPU Coder licence).

**Extension Step 2 — Algorithm → system.** BUILD streaming simulation (does the system work?) → VERIFY with PIL (numerical consistency, execution time, frame-rate feasibility — is generated code fast enough?) → DEPLOY standalone (camera input, processing, HR output without desktop; evaluate **latency, memory, load**). *Prototype in MATLAB → Build in Simulink → Verify with PIL → Deploy to hardware.* Also SIL; generate C/C++ or CUDA.

## Choosing edge hardware
| Raspberry Pi — lightweight SP | NVIDIA Jetson — AI-enabled edge |
|---|---|
| Green / POS / CHROM pipelines | Deep-learning rPPG |
| Lightweight face & ROI processing | Advanced face detection |
| Camera-based streaming prototypes | Higher-res video |
| Low-cost student projects; cost & access | GPU acceleration |
| Camera → Face ROI → Green/POS → HR | Camera → face detection → neural rPPG → HR |

**"Start lightweight. Scale when AI becomes the compute bottleneck."** Deployment requires code-generation-compatible algorithms, networks, and blocks. (Raspberry Pi is the rule book's recommended common target; Jetson is MathWorks' suggestion, not a rule-book requirement.)

Example shown: *Human Activity Classification with Machine Learning on Raspberry Pi* (ML-to-raspberry-pi-and-simulink repo).

## AI assistance / agentic workflows
MATLAB Copilot, Simulink Copilot, **MATLAB MCP Core Server**, MATLAB Agentic Toolkit, Simulink Agentic Toolkit, MCP Framework for MATLAB Production Server, LLMs with MATLAB, MATLAB MCP HTTP client (github.com/matlab). "The agent coordinates. The LLM suggests. Tools execute. You set goals and review results."

## Resources
- Software request: mathworks.com/academia/student-competitions/sp-cup.html
- Self-paced courses: matlabacademy.mathworks.com — MATLAB Onramp (2h), Simulink Onramp (2h), Image Processing Onramp (2h), Computer Vision Onramp (1.5h), Machine Learning Onramp (1h), Deep Learning Onramp (1.5h)
- MATLAB Copilot: mathworks.com/products/matlab-copilot.html
- AI for Engineering: mathworks.com/solutions/artificial-intelligence.html
- Image Processing & CV: mathworks.com/solutions/image-processing-computer-vision.html
- Signal Processing: mathworks.com/solutions/signal-processing.html
- MATLAB with Python: mathworks.com/products/matlab/matlab-and-python.html
- Embedded AI: mathworks.com/solutions/embedded-ai.html
