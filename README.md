# Energy-efficient resource optimization for UAV-assisted semantic-aware IoMT networks with NOMA

Simulation code for the paper: **"Energy-efficient resource optimization for UAV-assisted semantic-aware IoMT networks with NOMA"**, which has been published in Elsevier Physical Communication.

---

## 📄 About the Article

Unmanned aerial vehicle (UAV)-assisted Internet of Medical Things (IoMT) networks have emerged as a flexible solution for providing connectivity in remote and emergency healthcare scenarios. However, limited onboard energy, constrained communication and computational resources, and dynamic user distributions pose significant challenges to reliable and efficient medical data delivery. This paper develops an energy-efficient resource optimization framework for UAV-assisted IoMT networks by integrating semantic-aware communications with non-orthogonal multiple access (NOMA). By combining semantic-aware transmission, which reduces redundant data delivery through task-oriented information extraction, with NOMA-based spectrum sharing, the proposed framework significantly improves both spectral efficiency and energy utilization in dense medical networks.

The problem is formulated as a joint energy efficiency maximization task that simultaneously optimizes UAV deployment, user association, power allocation, and computational resource assignment under semantic reconstruction constraints. Due to the mixed-integer and non-convex nature of the problem, a hierarchical low-complexity solution is proposed. Specifically, fast global K-means clustering with fuzzy refinement is used for UAV placement and user association, followed by a grouping-matching mechanism for NOMA subcarrier allocation and closed-form resource optimization.

**Key Contributions:**
- Energy-efficient resource optimization framework for UAV-assisted IoMT networks
- Integration of semantic-aware communications with NOMA for improved spectral and energy efficiency
- Joint optimization of UAV deployment, user association, power allocation, and computational resource assignment
- Hierarchical low-complexity solution combining EFKM clustering, grouping-matching for NOMA subcarrier allocation, and convex resource optimization
- Guaranteed convergence with reduced computational complexity while preserving semantic consistency in medical report reconstruction

---

## 🔧 Requirements

- **Python** (3.7 or later recommended)
- **NumPy** - For numerical operations
- **SciPy** - For Voronoi diagrams and scientific computing
- **Matplotlib** - For plotting and visualization
- **Transformers** (optional) - For BERT-based semantic similarity calculation
- **Torch** (optional) - For BERT model inference

### Install Dependencies

```bash
pip install numpy scipy matplotlib
```

For semantic similarity with BERT (optional but recommended for full functionality):
```bash
pip install transformers torch
```

---

## 🚀 Usage

### Run the Simulation

Simply execute the main script in Python:

```bash
python main.py
```

---

## 📝 Citation

If you use this code for research that results in publications, please cite our original article:

```bibtex
@article{hosseini2026energy,
  title={Energy-Efficient Resource Optimization for UAV-Assisted Semantic-Aware IoMT Networks with NOMA},
  author={Hosseini, Maryam and Hosseini, Pouya and Abouei, Jamshid and Baladi, Elham and Mohammadi, Arash},
  journal={Physical Communication},
  pages={103203},
  month={Jun.},
  year={2026},
  publisher={Elsevier}
}
```

---

## 🤝 Contact

- Pouya Hosseini: hosseini.pouya7279@gmail.com

---
