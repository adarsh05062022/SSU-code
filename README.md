<div align="center">

# SSU
### Selective Subspace Unlearning for Text-to-Image Diffusion Models


<br>


**Adarsh Dubey · Mridul Sharma · Parimala Kancharla**

*Indian Institute of Technology Mandi, India*

<br>

[🌐 Project Website](https://ssuprl.netlify.app/) &nbsp; • &nbsp;
[📄 Research Paper](https://www.sciencedirect.com/science/article/pii/S0167865526002382) &nbsp; • &nbsp;
[💻 Source Code](https://github.com/adarsh05062022/SSU-code)

</div>

---

## 🔍 Overview

Machine unlearning aims to remove specific concepts or information from pretrained models while preserving their ability to generate unrelated content. However, existing approaches often modify large portions of model parameters, introducing unnecessary updates and degrading generation quality.

**We propose Selective Subspace Unlearning (SSU), a two-stage framework for efficient and retain-aware concept erasure in text-to-image diffusion models.**

SSU employs dual empirical Fisher-based parameter selection to identify distinct forgetting and retention subspaces, followed by masked Nash optimization to resolve residual gradient conflicts within the selected parameter space.

By selectively updating relevant parameters, SSU achieves effective concept removal while preserving generation quality and model utility.

## ✨ Highlights

- 🎯 **Selective Unlearning:** Identifies parameters relevant to forgetting and retention objectives.
- 🧠 **Dual Fisher Selection:** Separates forgetting and retention parameters with less than 1% overlap.
- ⚖️ **Masked Nash Optimization:** Resolves residual gradient conflicts within the selected subspace.
- ⚡ **Parameter Efficiency:** Updates only 10% of model parameters.
- 🛡️ **Robust Concept Erasure:** Evaluates removal of NSFW, artistic style, and object concepts.

## 🧪 Experimental Evaluation

We evaluate SSU across multiple experimental settings, including:

- Class-wise forgetting.
- Artistic style and object concept erasure.
- NSFW content removal.
- Adversarial robustness.
- Scalability across diffusion architectures.
- Generalization to image-to-image generation models.

**Models:** Stable Diffusion v1.4, Stable Diffusion XL (SDXL), and Stable Diffusion 3 (SD3).

**Evaluation:** Forgetting effectiveness, retention performance, FID, CLIP Score, and adversarial robustness.

## 📄 Publication

**Selective Subspace Unlearning for Text-to-Image Diffusion Models**

- **Authors:** Adarsh Dubey, Mridul Sharma, Parimala Kancharla
- **Journal:** Pattern Recognition Letters
- **Publisher:** Elsevier
- **Volume:** 207 (2026), Pages 260–265
- **DOI:** [10.1016/j.patrec.2026.07.006](https://doi.org/10.1016/j.patrec.2026.07.006)

### Citation

```bibtex
@article{dubey2026selective,
  title={Selective subspace unlearning for text-to-image diffusion models},
  author={Dubey, Adarsh and Sharma, Mridul and Kancharla, Parimala},
  journal={Pattern Recognition Letters},
  volume={207},
  pages={260--265},
  year={2026},
  doi={10.1016/j.patrec.2026.07.006}
}
```

---

<div align="center">

**🌐 [Project Website](https://ssuprl.netlify.app/)**

**📄 [Read the Full Paper](https://www.sciencedirect.com/science/article/pii/S0167865526002382)**

If you find our work useful, please consider giving this repository a ⭐.

*Towards Efficient, Selective, and Retain-Aware Machine Unlearning.*

</div>
