# Data and model sources

| Source | Role | Attribution |
|---|---|---|
| MASC | Supplemental Chat, Map and Setting examples, mapped in code | [Authors' repository](https://github.com/Ali-Aahmed/MASC-Dataset), MIT release |
| Enrico | Supplemental news screens mapped to reading | [Authors' dataset](https://userinterfaces.aalto.fi/enrico/) and [repository](https://github.com/luileito/enrico). Screenshot redistribution licensing remains unverified. Images stay local. |
| Team screenshots | Primary training and internal evaluation | Supplied category folders in screenshots-project. Raw images, filenames and OCR transcripts stay local. The owner approved publishing both fitted models, including learned TF-IDF vocabulary. |
| CLIP | Frozen 512-dimensional image representation | [OpenAI CLIP](https://github.com/openai/CLIP), MIT. [Xenova ONNX conversion](https://huggingface.co/Xenova/clip-vit-base-patch32), pinned revision 6ef1ebc and SHA-256 checked during setup. |
| RapidOCR | Automatic text extraction on CPU | [RapidOCR release](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/), Apache 2.0. The package includes PaddleOCR-derived PP-OCRv4 models whose checksums are verified. |

Public labels supply training targets. Public metadata is used for acquisition, provenance and grouping. Image pixels supply all classifier inputs.

The historical main branch contains the earlier CORD, Flowers, Screen2Words, synthetic and Qwen studies. Those sources do not enter the two experiments implemented on this branch.
