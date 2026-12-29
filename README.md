# NeuroScribe

A local handwriting recognition and neural network experimentation lab. NeuroScribe uses PyTorch, a Streamlit frontend and n8n to train and compare models without paid services. A locally trained MNIST CNN is included so a fresh installation can try digit recognition without training a model first.

## Explore the frontend

Open the dashboard at http://127.0.0.1:8501 and use the left navigation:

- **Drawing studio:** draw a digit, see a prediction and optionally save your intended label.
- **Text recognition:** write one English text line or upload a PNG/JPEG to recognize letters, words, names and multi-digit numbers locally.
- **Experiments:** configure training and compare the status and metrics of previous runs.
- **Model evaluation:** inspect learning curves, a confusion matrix, errors, labeled drawings and test images for the selected model.
- **Reports:** start an MNIST comparison and view or download its report.

Choose the active completed model in the sidebar. The best completed MNIST run by validation accuracy is selected by default. Existing data and model files remain in `data/`.

## What happens

1. The built-in scikit-learn digits dataset contains 1,797 8×8 images. The separate MNIST dataset contains 60,000 28×28 training images and 10,000 official test images and is downloaded using TorchVision.
2. Digits uses a fixed stratified 60/20/20 train/validation/test split. MNIST reserves 1,000 examples from its training set for validation, takes a fixed stratified subset of the remaining 59,000 for training, and uses the official 10,000-image test set. The best epoch is selected by validation accuracy.
3. The API trains on CPU, saves weights and metrics to `data/`, and queues one run at a time. The dashboard compares runs, shows learning curves and a confusion matrix, and predicts held-out samples or a drawing.
4. The original n8n workflow queues one training request and waits for its final status. A separate MNIST workflow trains an MLP and CNN in sequence, compares validation scores and saves a Markdown report.

## Get started on Windows

Install Python 3.11 and Docker Desktop. Docker is only needed for n8n; the dashboard and training API can also run on their own. From the project folder in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\start.ps1
```

Open http://127.0.0.1:8501. The API documentation is at http://127.0.0.1:8000/docs. The startup script launches hidden API and dashboard processes and starts the n8n Docker container. Python services and the n8n editor listen only on localhost. To stop n8n, run `docker compose stop`; stop the Python processes through Task Manager when no longer needed. The script skips a port that is already in use, so check for conflicts if a different service owns a port.

The first installation requires internet access for Python dependencies and, if used, the n8n image. See the official PyTorch selector for a CPU-only installation appropriate for your machine. No API keys are required. The bundled model is registered on first launch when the run database is empty. MNIST is downloaded automatically when training or detailed MNIST evaluation is first requested.

### Set up local English text recognition

In the activated Python environment, run `.\setup-ocr.ps1` from the project folder. This installs the optional dependencies in `requirements-ocr.txt` and downloads EasyOCR's English recognition and detection weights into `data/ocr-models`. The download is needed once; recognition then runs locally on the CPU and does not send images to an online AI service. After installing, restart the API and dashboard, then open **Text recognition**.

Draw one horizontal line with clear, separated English characters, or upload a PNG/JPEG (up to 5 MB). Review and correct the output: names, cursive or overlapping handwriting can be misread. Uploaded images can contain multiple text regions; the displayed text is joined in detection order and does not guarantee original line formatting. The original MNIST digit model remains available in **Drawing studio**. OCR is a separate pretrained model and its results are not reflected in the digit model's accuracy metrics. [EasyOCR](https://github.com/JaidedAI/EasyOCR) is the OCR library and provides its English model files.

Use **Expected characters** to restrict output to letters or numbers when the input contains only those characters. This can avoid some substitutions (such as `|` for a letter) but can also remove intended punctuation and does not guarantee higher accuracy. Leave it on **Mixed text** for combined letters and numbers. A small evaluation, including real handwritten words, is described in [OCR benchmark](OCR_BENCHMARK.md); it showed that cursive handwriting remains a substantial limitation.

### Set up the handwriting model

For the optional [Microsoft TrOCR small handwritten model](https://huggingface.co/microsoft/trocr-small-handwritten), run `./setup-handwriting.ps1` in PowerShell and restart the API and dashboard. It needs internet access once to download a roughly 246 MB checkpoint, then runs locally on CPU. Setup requires PyTorch 2.6 or newer and verifies the checkpoint SHA-256. Choose **Handwriting (TrOCR)** for one horizontal line, or **Standard text (EasyOCR)** for multiple text regions and character restrictions. The handwriting model may substitute or invent characters, especially with unfamiliar names, isolated letters or difficult writing. Review all results. The comparison in [OCR benchmark](OCR_BENCHMARK.md) is small and does not establish performance on your handwriting.

For an additional single-word option, run `./setup-word-ocr.ps1` and restart the API and dashboard. This installs ONNX Runtime and downloads the roughly 13 MB [SimpleHTR word model](https://huggingface.co/PellelNitram/xournalpp-htr-simple-htr) once; it then runs locally on CPU. Select **Single handwritten word (SimpleHTR)** and draw or upload exactly one cropped word. On the small handwritten-word comparison it made fewer character-level errors than TrOCR but correctly matched fewer complete words; compare the outputs and review both. This model cannot reliably read multiple words or text lines.

For local word-model fine-tuning and a full official test-set comparison, see
[WORD_TRAINING.md](WORD_TRAINING.md). The training script adapts a free,
MIT-licensed TrOCR training project to CPU operation with cached encoder
features. A completed, evaluated checkpoint can appear as **Fine-tuned
handwritten words** in the text-recognition screen. It is intended for word
crops and its benchmark does not establish accuracy on unfamiliar names,
numbers, new vocabulary or new writers.

To use the frontend without Docker, activate the environment and run these commands in two separate terminals:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

### Included model and evaluation

The bundled CNN was trained locally on 59,000 MNIST training images with augmentation for five epochs; 1,000 training images were reserved for validation. Its recorded accuracy was 98.9% on that validation split and 98.79% on the official 10,000-image test set. The test set was inspected during previous experiments, and these results do not establish accuracy on new users' drawings. The checkpoint and training metadata are in `assets/`. Original datasets, local databases, drawings, n8n credentials and personal run history are not included.

## n8n workflow

The supplied `compose.yaml` runs n8n 3.7.6 in Docker Desktop, with persistent data in a Compose-managed `neural_lab_n8n_data` volume. Start everything with `.\start.ps1`, then open http://localhost:5678. On first use, complete n8n's owner setup with your own details and password. Import the desired JSON file from `workflow/` into the n8n editor using **Import from File**. Open **NeuroScribe - Train CNN** and choose **Execute workflow**. The first HTTP node queues a run; **Wait for training result** waits up to 120 seconds and returns its final status and metrics. Open the dashboard and refresh to compare the results. A busy queue or a long run can exceed this limit; in that case the workflow errors but training continues in the background.

Edit the HTTP node's JSON body to change model (`mlp` or `cnn`), epochs (1–50), learning rate or seed. The workflow uses `host.docker.internal` to reach the API from the n8n container. If you install a native n8n instance instead, change that node's URL to `http://127.0.0.1:8000/runs`. To import the workflow into a different instance, use its editor's import-from-file option. Keep the Docker volume to preserve the imported workflow and n8n account across container restarts.

The included workflow uses an HTTP Request node; it does not require n8n's optional Python task runner. Training runs in the separate Windows Python API.

### MNIST comparison

Open **NeuroScribe - Compare MNIST Models** in n8n and click **Execute workflow**. The default comparison trains each model for one epoch on the same 6,000 MNIST training images, uses the same 1,000-image validation set to select a model, and evaluates both against the official 10,000 test images. The monitor waits up to 300 seconds; timing out does not cancel queued or running jobs. The results and downloadable report appear under **Reports** in the dashboard and in `data/reports/`. You can adjust the request body in n8n. Running larger experiments may take substantially longer on CPU. The report compares only models trained on the same dataset and labels the actual sample counts.

### Improved MNIST training

Select MNIST in the dashboard to configure the number of training images, epochs and training-only augmentation. The augmentation option is enabled by default for newly submitted MNIST runs: it applies mild random rotations (up to 12 degrees), translations (up to two pixels) and scaling to training batches. Validation and test images are not augmented. Set 59,000 images and five epochs to repeat the fuller local configuration. Newly submitted MNIST runs also use `center_mass_v1` to center canvas drawings; legacy runs retain their original preprocessing. A separate n8n workflow, **NeuroScribe - Train Improved MNIST CNN**, queues this configuration and waits up to 15 minutes. A timeout does not cancel the training job.

The detailed baseline comparison report can be recreated from the corresponding saved runs. The IDs below refer to the original local experiment database and must be replaced with run IDs available on your installation:

```powershell
python tools\accuracy_report.py --baseline 66c9249218b9 --improved 8934be2964b1 --augmentation-pair 1b6443ec3766 1d12dad45b66
```

The report includes a drawing diagnostic made from resized and shifted MNIST validation images. It is synthetic and overlaps the validation set used during model selection, so it is not a measure of accuracy on new human drawings. The original MNIST test set has been examined in prior experiments and is not a fresh independent test. Training size, epoch count and augmentation changed together, so their separate contributions are not established by this comparison.

### Labeled drawings and error analysis

After predicting a drawing, select the digit you intended and click **Save labeled drawing**. Original drawings and your labels are stored locally in SQLite. They are evaluation examples only and are not added to either training set. The selected model is evaluated on up to the 500 most recent saved drawings; use the error filter to inspect wrong predictions. MNIST comparison reports evaluate the same saved drawings with both models and show N/A if none exist. These are self-reported labels: a small or non-representative set does not establish real-world accuracy. The test-image error analysis additionally lists up to 30 misclassified examples with their true label, prediction and confidence.

## Understanding results

Choose hyperparameters based on validation performance; repeated selection using the displayed test set biases the test estimate. The confusion matrix uses rows for actual labels and columns for predicted labels. The dataset is small and results do not establish general performance on other handwriting or real-world photographs.

Select a completed run, draw one large digit on the black canvas, and choose **Recognize digit**. Use the canvas trash icon to clear it. The drawing is converted to grayscale, cropped and resized to 8×8 or 28×28 pixels according to the selected model. Your drawings may differ from the model's training images, so predictions can be wrong and the displayed confidence is not a guarantee. This feature accepts drawings on the canvas; arbitrary image upload is not implemented. Run results and model files stay locally in `data/`. Back up that folder if needed.

## Sources

- [n8n Community edition](https://support.n8n.io/article/can-i-get-n-8-n-for-free)
- [n8n Docker installation](https://docs.n8n.io/hosting/installation/docker/)
- [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [TorchVision MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html)
- [PyTorch installation](https://pytorch.org/get-started/locally/)
