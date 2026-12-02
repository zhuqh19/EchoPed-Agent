<div align="center">
  
  <h1>EchoPed-Agent: A Traceable Multi-Agent Framework for Pediatric Echocardiography Diagnosis</h1>
  
  <h3>Introduction</h3>
  <a href="">
    <img src="assets/introduction.png" width="50%" alt="EchoPed-Agent Teaser">
  </a> 

  <h3>Framework</h3>
  <a href="">
    <img src="assets/framework.jpg" width="100%" alt="EchoPed-Agent Teaser">
  </a>

</div>

## 📰 News
* **[2026-12-01]**: 🎇 Our paper is accepted by AAAI-2027!
* **[2026-12-01]**: 🚀 Pretrained weight for EchoPed-SAM3 is released! Please visit https://huggingface.co/zhuqh19/EchoPed-SAM3.

## 🚀 Modules

- `EchoPedAgent.py`: CLI, case selection, and agent orchestration.
- `echoped_settings.py`: project-relative paths and directly editable API settings.
- `llm_client.py`: shared OpenAI-compatible client.
- `manager_agent.py`: function calling and local intent routing.
- `summarizer_agent.py`: question answering and report generation.
- `sam3_inference.py`: fine-tuned model loading and video segmentation.
- `area_length_method.py`: mask geometry, cardiac-cycle analysis, and LVEF estimation.
- `diagnostic_pipeline.py`: dual-view workflow, result caching, plots, frames and JSON output.

## 🛠️ Installation

### 1. Set up the SAM3 environment

EchoPed-SAM3 builds on Segment Anything Model 3 (SAM3). Follow the [official SAM3 installation guide](https://github.com/facebookresearch/sam3#installation) to create the Conda environment, install CUDA-compatible PyTorch and torchvision, and install the SAM3 package and its dependencies.

```bash
conda activate sam3
```

If the SAM3 environment is already installed, reuse it instead of creating a new one. Use a SAM3/PyTorch/CUDA combination compatible with your GPU and the SAM3 source bundled with EchoPed-Agent. The official SAM3 guide recommends Python 3.12 or newer, PyTorch 2.7 or newer, and a CUDA-compatible GPU with CUDA 12.6 or newer; these are upstream prerequisites, not independently validated EchoPed-Agent version guarantees.

### 2. Install additional EchoPed-Agent dependencies

Return to the EchoPed-Agent repository root and install the additional requirements in the same environment:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The requirements include `openai` for LLM calls, `scipy` for cardiac-cycle analysis, `matplotlib` for curve visualization, `opencv-python-headless` for video and mask processing, `hydra-core` for model configuration, `Pillow` for image preprocessing, and `pycocotools` for the SAM3 data utilities used during inference. NumPy is kept in the range required by the upstream SAM3 package (`>=1.26,<2`); OpenCV is constrained below 4.12 to avoid the NumPy 2 requirement of newer wheels on Python 3.12. PyTorch and torchvision are installed through the official SAM3 instructions, not this requirements file.

If a compatible `opencv-python` (or another compatible OpenCV distribution) is already installed, remove the `opencv-python-headless` line from `requirements.txt` before installing to avoid installing multiple packages that provide `cv2`. The headless package is suitable for Linux GPU servers without a graphical desktop.

### 3. Verify the installation

From the EchoPed-Agent repository root, check the direct dependencies and the SAM3 imports used by the application:

```bash
python -c "import torch, numpy, cv2, scipy, matplotlib, PIL, hydra, openai, pycocotools; print('Dependencies OK'); print('CUDA available:', torch.cuda.is_available())"
python -c "import sam3_inference; import sam3; print('SAM3 source:', sam3.__file__)"
```

The second command uses the bundled SAM3 source path configured by `echoped_settings.py`. Install the fine-tuned checkpoint described below before testing actual model loading. No original SAM3 checkpoint is needed for the current single-checkpoint inference workflow.

## 📚 Required resources

Keep `sam3_code/sam3/`, the BPE vocabulary, and `weight/EchoPed-SAM3.pt` (a complete fine-tuned state dictionary, you can download our weight at ). Override the checkpoint path with `ECHOPED_CHECKPOINT_PATH` if necessary. Base weights `sam3.pt` are not loaded; automatic Hugging Face downloads are disabled. The loader uses strict state-dictionary matching.

## 🛠️ API Configuration and Usage

Edit these values in `echoped_settings.py` before running LLM-powered tasks:

```python
API_KEY = "your-api-key"
BASE_URL = "https://api.bitidea.cn/v1"
MODEL = "gpt-5.4-mini"
```

No API environment variables are required or read by these settings. Use your provider's base URL and exact model identifier. Leave the key blank in public source code. Restart the process after changing the settings. The `--no-agent` and standalone quantification commands do not require an API key.

Run from the repository root:

```bash
python -c "from sam3_inference import get_model; get_model()"
python EchoPedAgent.py --a4c example_pairs/CR32a7558-CR32a7585-000056.avi --psax example_pairs/CR32a7558-CR32a7585-000027.avi --no-agent
python area_length_method.py --a4c example_pairs/CR32a7558-CR32a7585-000056.avi --psax example_pairs/CR32a7558-CR32a7585-000027.avi
python EchoPedAgent.py
```
## 📝 Citation

If you find EchoPed-Agent useful for your research or work, please consider citing our paper:

```bibtex
