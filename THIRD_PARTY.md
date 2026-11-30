# Data and model sources

| Source | Role | Attribution |
|---|---|---|
| MASC | Original Chat/Map/Setting mappings plus 69 user-approved product/social images, with image-specific labels | [Authors' repository](https://github.com/Ali-Aahmed/MASC-Dataset), MIT release. Images stay local; source inventories and archive members are published. |
| Enrico | Original news-to-reading mapping plus 11 user-approved media screenshots | [Authors' dataset](https://userinterfaces.aalto.fi/enrico/) and [repository](https://github.com/luileito/enrico). Screenshot redistribution licensing remains unverified. Images stay local. |
| Team screenshots | Primary training and internal evaluation | Supplied category folders in screenshots-project. Raw images, filenames and OCR transcripts stay local. The owner approved publishing both fitted models, including learned TF-IDF vocabulary. |
| CLIP | Frozen 512-dimensional image representation | [OpenAI CLIP](https://github.com/openai/CLIP), MIT. [Xenova ONNX conversion](https://huggingface.co/Xenova/clip-vit-base-patch32), pinned revision 6ef1ebc and SHA-256 checked during setup. |
| RapidOCR | Automatic text extraction on CPU | [RapidOCR release](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/), Apache 2.0. The package includes PaddleOCR-derived PP-OCRv4 models whose checksums are verified. |

Public labels supply training targets. Public metadata is used for acquisition, provenance and grouping. Image pixels supply all classifier inputs.

The reviewed expansion retains the original UI label, approved content label, app identity and its evidence, image hash, and frozen train/test allocation in [reviewed_public.csv](research/reviewed_public.csv). User approval was for the complete two-folder batch. No global List/Home/Profile/MediaPlayer remapping is implied.

The historical main branch contains the earlier CORD, Flowers, Screen2Words, synthetic and Qwen studies. Those sources do not enter the two experiments implemented on this branch.
