# storylight-models

Model files that the Storylight photo app downloads on request. Each is a release asset (too big for a plain git file); the app checks every download against the sha256 below.

## scunet_dml_fp16.onnx (release `models-v1`)

- **What:** SCUNet (Swin-Conv-UNet) colour denoiser for real camera noise, fixed 512 x 512 input, fp16 weights with fp32 in and out, arranged to run on DirectML. Used by Storylight's "Trained denoise".
- **Source:** Kai Zhang, Yawei Li, Jingyun Liang, Jiezhang Cao, Yulun Zhang, Hao Tang, Deng-Ping Fan, Radu Timofte, Luc Van Gool, "Practical Blind Image Denoising via Swin-Conv-UNet and Data Synthesis", 2022. Code and weights: https://github.com/cszn/SCUNet
- **Licence:** Apache-2.0, copyright 2022 Kai Zhang (see `LICENSE` and `NOTICE`). This file is a modified version of the authors' model (format, tile size and number format changed, not the network).
- **Conversion steps:**
  1. Load the authors' `scunet_color_real_psnr.pth` weights (71,982,841 bytes, sha256 `fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e`) strictly into the authors' `network_scunet.py`.
  2. Export with `torch.onnx.export`: opset 17, static 1 x 3 x 512 x 512 input. ONNX Runtime against PyTorch on the CPU agrees to 3.6e-07.
  3. Rebuild for DirectML: constant folding; the 56 window-attention `Einsum` nodes rewritten as 3-D MatMuls (DirectML runs the Einsum form about 7 times slower); fp16 weights with fp32 inputs and outputs; equal constants stored once; one file.
  4. Check against the PyTorch fp32 answer on a parity tile: at most 0.094 of 255 apart.
- **Size:** 59,267,855 bytes
- **sha256:** `dc7553bb49965ac8918ff1b1950619633e386122c645d39105f375363ce7f687`
- **Download:** the `scunet_dml_fp16.onnx` asset of release `models-v1` of this repository.

## efficientvit_seg_b1_ade20k_512x768.onnx and efficientvit_seg_b1_ade20k_768x512.onnx (release `regions-v1`)

- **What:** EfficientViT-Seg B1 trained on ADE20K (150 classes), the region model behind Storylight's AI masks (sky, plants, water, ground, buildings, people) and Auto Texture. Two fixed inputs: 512 high x 768 wide (landscape) and 768 high x 512 wide (portrait); logits at 1/8 scale.
- **Source:** Han Cai, Junyan Li, Muyan Hu, Chuang Gan, Song Han, EfficientViT. Code: https://github.com/mit-han-lab/efficientvit. Weights: `efficientvit_seg_b1_ade20k.pt` from https://huggingface.co/han-cai/efficientvit-seg (19,339,726 bytes, sha256 `59cca6a7ff4d1a6494b7f12072c6a68fee40ef401e971f26af01a2e0f3c8f5e7`).
- **Licence:** Apache-2.0 (see `LICENSE` and `NOTICE`). These files are a modified version of the authors' model: the file format and fixed input size changed, not the network. The weights were trained on ADE20K, whose images are offered for non-commercial research.
- **Conversion steps:** load the weights into the authors' model, export with `torch.onnx.export` at each fixed size, and check each file against PyTorch with ONNX Runtime (largest difference 1e-4 to 3e-4).
- **Size:** 19,312,501 bytes each
- **sha256:** 512x768 `55e80a37036985a8573e6909a6f25c04028934fba8b764134a3d8ebd7e838030`; 768x512 `f55ad3f8de6ab359111448fca0cb669147f60cac44c1ade28f1064003f81bb9d`
- **Download:** the two assets of release `regions-v1` of this repository.
