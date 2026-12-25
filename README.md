# Awesome LLM Systems Papers

A curated list of Large Language Model systems related academic papers, articles, tutorials, slides and projects. Star this repository, and then you can keep abreast of the latest developments of this booming research field.

## Trends at a Glance (2024 → 2026)

Three eras, one lens: **what unit of work the system optimizes** — a request (2024), a session or
reasoning trace (2025), a whole agent trajectory (2026).

![Three eras of LLM systems research](trends/fig_era_evolution_attempt2.png)

Serving is still the largest area in absolute terms, but its share of the list fell from **49% to
33%** — the growth went to kernel/model co-design (3 → 29 papers), agentic systems (4 → 22),
AI-for-systems (5 → 16) and edge (2 → 14).

![Papers per sub-area, 2024-2026](trends/fig_landscape.png)

The fastest-rising techniques by share of the year's papers: **agentic / multi-agent** (1.0% → 13.1%),
**compiler / kernel / megakernel** (0.0% → 10.2%), **speculative decoding** (1.0% → 5.7%),
**sparse attention** (1.0% → 4.5%) and **energy / power** (1.0% → 3.3%).

**→ Full analysis, per-technique numbers and reproduction scripts: [`trends/`](trends/)**

## Table of Contents

- [Trends at a Glance](#trends-at-a-glance-2024--2026)
- [LLM Systems](#llm-systems)
  - [Training](#training)
    - [Pre-training](#pre-training)
    - [Post Training](#systems-for-post-training--rlhf)
    - [Fault Tolerance / Straggler Mitigation](#fault-tolerance--straggler-mitigation)
  - [Serving](#serving)
    - [LLM serving](#llm-serving)
    - [Agent Systems](#agent-systems)
    - [Serving at the edge](#serving-at-the-edge)
    - [System Efficiency Optimization - Model Co-design](#system-efficiency-optimization---model-co-design)
    - [Systems for Emerging Model Architectures](#systems-for-emerging-model-architectures)
  - [Multi-Modal Training Systems](#multi-modal-training-systems)
  - [Multi-Modal Serving Systems](#multi-modal-serving-systems)
  - [World Model & Embodied AI Systems](#world-model--embodied-ai-systems)
- [LLM for Systems](#llm-for-systems)
- [Industrial LLM Technical Report](#industrial-llm-technical-report)
- [ML Conferences](#ml-conferences)
  - [NeurIPS 2025](#neurips-2025)
- [LLM Frameworks](#llm-frameworks)
  - [Training](#training-1)
  - [Post-Training](#post-training)
  - [Serving](#serving-1)
- [ML Systems](#ml-systems)
- [Survey Paper](#survey-paper)
- [LLM Benchmark / Leaderboard / Traces](#llm-benchmark--leaderboard--traces)
- [Related ML Readings](#related-ml-readings)
- [MLSys Courses](#mlsys-courses)
- [Other Reading](#other-reading)


## LLM Systems
### Training
#### Pre-training

<details>
<summary><b>Before 2024</b></summary>

- [Megatron-LM](https://arxiv.org/pdf/1909.08053.pdf): Training Multi-Billion Parameter Language Models Using Model Parallelism
- [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/pdf/2104.04473.pdf)
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/pdf/2205.05198.pdf)
- [Optimized Network Architectures for Large Language Model Training with Billions of Parameters](https://arxiv.org/pdf/2307.12169.pdf) | MIT
- [Carbon Emissions and Large Neural Network Training](https://arxiv.org/pdf/2104.10350.pdf?fbclid=IwAR2o0_3HCtTnMxKbXka0OPrHzl8sCzQSSOYp0AOav76-zVWl_pYek2jX8Pk) | Google, UCB

</details>

<details>
<summary><b>2024</b></summary>

- [Perseus](https://arxiv.org/abs/2312.06902v1): Removing Energy Bloat from Large Model Training | SOSP' 24
- [MegaScale](https://arxiv.org/abs/2402.15627): Scaling Large Language Model Training to More Than 10,000 GPUs | ByteDance
- [DISTMM](https://www.usenix.org/conference/nsdi24/presentation/huang): Accelerating distributed multimodal model training | NSDI' 24
- [Pipeline Parallelism with Controllable Memory](https://arxiv.org/abs/2405.15362) | Sea AI Lab
- [Boosting Large-scale Parallel Training Efficiency with C4](https://arxiv.org/abs/2406.04594): A Communication-Driven Approach
- [Scaling Beyond the GPU Memory Limit for Large Mixture-of-Experts Model Training](https://openreview.net/pdf?id=uLpyWQPyF9) | ICML' 24
- [Alibaba HPN:](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf) A Data Center Network for Large Language ModelTraining
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (Section 3)
- Enabling Parallelism Hot Switching for Efficient Training of Large Language Models | SOSP' 24
- [Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/abs/2410.21680)
- [ScheMoE](https://dl.acm.org/doi/10.1145/3627703.3650083): An Extensible Mixture-of-Experts Distributed Training System with Tasks Scheduling | EuroSys '24
- [DynaPipe](https://arxiv.org/abs/2311.10418) : Optimizing Multi-task Training through Dynamic Pipelines | EuroSys '24
- [HAP](https://dl.acm.org/doi/10.1145/3627703.3650074): SPMD DNN Training on Heterogeneous GPU Clusters with Automated Program Synthesis | EuroSys'24
- [Demystifying Workload Imbalances in Large Transformer Model Training over Variable-length Sequences](https://arxiv.org/abs/2412.07894) | PKU
- [Improving training time and GPU utilization in geo-distributed language model training](https://arxiv.org/abs/2411.14458)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [Megalodon](https://arxiv.org/abs/2404.08801): Efficient LLM Pretraining and Inference with Unlimited Context Length

</details>

<details>
<summary><b>2025</b></summary>

- [Comet](https://arxiv.org/pdf/2502.19811): Fine-grained Computation-communication Overlapping for Mixture-of-Experts | ByteDance
- [ByteScale](https://arxiv.org/pdf/2502.21231) : Efficient Scaling of LLM Training with a 2048K Context Length on More Than 12,000 GPUs | ByteDance
- [SPPO](https://arxiv.org/abs/2503.10377):Efficient Long-sequence LLM Training via Adaptive Sequence Pipeline Parallel Offloading
- [TileLink: Generating Efficient Compute-Communication Overlapping Kernels using Tile-Centric Primitives](https://arxiv.org/abs/2503.20313) | MLSys' 25
- [Every FLOP Counts](https://arxiv.org/abs/2503.05139): Scaling a 300B Mixture-of-Experts LING LLM without Premium GPUs| Ant Group
- [FlexSP](https://dl.acm.org/doi/abs/10.1145/3676641.3715998): Accelerating Large Language Model Training via Flexible Sequence Parallelism | ASPLOS '25
- [WeiPipe](https://dl.acm.org/doi/pdf/10.1145/3710848.3710869): Weight Pipeline Parallelism for Communication-Effective Long-Context Large Model Training | PPoPP ’25
- [WLB-LLM: Workload-Balanced 4D Parallelism for Large Language Model TraininG](https://arxiv.org/pdf/2503.17924) | OSDI' 25
- [Mixtera](https://mboether.com/assets/pdf/bother2025mixtera.pdf): A Data Plane for Foundation Model Training | ETH
- [Flex Attention](https://arxiv.org/abs/2412.05496): A Programming Model for Generating Optimized Attention Kernels | MLSys' 25
- [Balancing Pipeline Parallelism with Vocabulary Parallelism](https://arxiv.org/abs/2411.05288) | MLSys' 25
- [SlimPipe](https://arxiv.org/abs/2504.14519): Memory-Thrifty and Efficient Pipeline Parallelism for Long-Context LLM Training | Kuaishou
- [Scaling Llama 3 Training with Efficient Parallelism Strategies](https://aisystemcodesign.github.io/papers/Llama3-ISCA25.pdf) | ISCA' 25
- [Lumos](https://arxiv.org/abs/2504.09307) : Efficient Performance Modeling and Estimation for Large-scale LLM Training| MLSys' 25
- [BurstEngine](https://arxiv.org/abs/2509.19836): an Efficient Distributed Framework for Training Transformers on Extremely Long Sequences of over 1M Tokens
- [Robust LLM Training Infrastructure at ByteDance](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Sailor: Automating Distributed Training over Dynamic, Heterogeneous, and Geo-distributed Clusters](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Tempo: Compiled Dynamic Deep Learning with Symbolic Dependence Graphs](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Mycroft: Tracing Dependencies in Collective Communication Towards Reliable LLM Training](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [DCP: Addressing Input Dynamism In Long-Context Training via Dynamic Context Parallelism](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [TrainVerify: Equivalence-Based Verification for Distributed LLM Training](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Collective Communication for 100k+ GPUs](https://arxiv.org/abs/2510.20171): Large-scale collective communication optimization for massive GPU clusters

</details>

**2026**
- [Arena](https://arxiv.org/abs/2403.16125): Efficiently Training Large Models via Dynamic Scheduling and Adaptive Parallelism Co-Design | EuroSys' 26
- [Zeppelin](https://arxiv.org/abs/2509.21841): Balancing Variable-length Workloads in Data Parallel Large Model Training | EuroSys' 26
- [RDMA Point-to-Point Communication for LLM Systems](https://arxiv.org/abs/2510.27656): RDMA-based point-to-point communication optimization for distributed LLM systems | MLSys' 26
- [MoEBlaze](https://arxiv.org/abs/2601.05296): Breaking the Memory Wall for Efficient MoE Training on Modern GPUs | MLSys' 26
- [Kareus](https://arxiv.org/abs/2601.17654): Joint Reduction of Dynamic and Static Energy in Large Model Training | OSDI' 26
- [AXLearn](https://arxiv.org/abs/2507.05411): Modular Large Model Training on Heterogeneous Infrastructure | MLSys' 26
- [MoSE](https://arxiv.org/abs/2602.06154): Mixture of Slimmable Experts for Efficient and Adaptive Language Models
- [MegaScale-MoE](https://arxiv.org/abs/2505.11432): Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production | EuroSys' 26
- [MegaScale-Data](https://arxiv.org/abs/2504.09844): Scaling DataLoader for Multisource Large Foundation Model Training | EuroSys' 26
- [HetAuto](https://dl.acm.org/doi/10.1145/3767295.3803590): Cross-Cluster Auto-Parallelism for Heterogeneous Distributed Training | EuroSys' 26
- [HARP](https://dl.acm.org/doi/10.1145/3767295.3803603): Orchestrating Automated Parallel Training on Heterogeneous GPU Clusters | EuroSys' 26
- [Crimson](https://dl.acm.org/doi/10.1145/3767295.3803606): Collaborative Parameter Updates for Efficient Pipeline Training of Large Language Models | EuroSys' 26
- [Suika](https://dl.acm.org/doi/10.1145/3767295.3803623): Efficient and High-quality Re-scheduling of 3D-parallelized LLM Training Jobs in Shared Clusters | EuroSys' 26
- [Efficient and Adaptable Overlapping for Computation and Communication via Signaling and Reordering](https://dl.acm.org/doi/10.1145/3767295.3769370) | EuroSys' 26
- [BOOST](https://arxiv.org/abs/2512.12131): BOttleneck-Optimized Scalable Training Framework for Low-Rank Large Language Models | MLSys' 26
- [MTraining](https://arxiv.org/abs/2510.18830): Distributed Dynamic Sparse Attention for Efficient Ultra-Long Context Training | MLSys' 26
- [ProTrain](https://arxiv.org/abs/2406.08334): Efficient LLM Training via Automatic Memory Management | MLSys' 26
- [DreamDDP](https://arxiv.org/abs/2502.11058): Accelerating Data Parallel Distributed LLM Training with Layer-wise Scheduled Partial Synchronization | MLSys' 26
- [Multipath Collective Communication Beyond Scale-up Networks in GPU Clouds](https://dl.acm.org/doi/10.1145/3767295.3769330) | EuroSys' 26
- [STAlloc: Enhancing Memory Efficiency in Large-Scale Model Training through Spatio-Temporal Allocation Planning](https://dl.acm.org/doi/10.1145/3767295.3769335) | EuroSys' 26
- [Maya: Optimizing Deep Learning Training Workloads using GPU Runtime Emulation](https://dl.acm.org/doi/10.1145/3767295.3769366) | EuroSys' 26
- [Bridging the GPU Utilization Gap: Predictive Multi-Dimensional Resource Scheduling for AI Workloads](https://dl.acm.org/doi/10.1145/3767295.3803579) | EuroSys' 26
- [Reducing the GPU Memory Bottleneck with Lossless Compression for ML](https://dl.acm.org/doi/10.1145/3767295.3803595) | EuroSys' 26
- [Efficient Long-Context LM Training by Core Attention Disaggregation](https://mlsys.org/virtual/2026/oral/3754) | MLSys' 26
- [Zorse: Optimizing LLM Training Efficiency on Heterogeneous GPU Clusters](https://mlsys.org/virtual/2026/poster/3636) | MLSys' 26
- [Unleashing Scalable Context Parallelism via Fully Connected Pipeline](https://mlsys.org/virtual/2026/oral/3822) | MLSys' 26
- [FlexTrain: Scalable Hybrid-Parallel Training for Long-Context LLMs](https://mlsys.org/virtual/2026/poster/3553) | MLSys' 26
- [veScale-FSDP: Flexible and High-Performance FSDP at Scale](https://mlsys.org/virtual/2026/poster/3637) | MLSys' 26
- [HexiScale: LLM Training over Heterogeneous Hardware](https://mlsys.org/virtual/2026/poster/3605) | MLSys' 26
- [FP8-Flow-MoE: Casting-Free FP8 Recipe for MoE without Double Quantization Error](https://mlsys.org/virtual/2026/oral/3737) | MLSys' 26
- [PithTrain](https://arxiv.org/abs/2605.31463): A Compact and Agent-Native MoE Training System with 4D Parallelism and FP8 | CMU
- [Olmix](https://arxiv.org/abs/2602.12237): A Framework for Data Mixing Throughout LM Development | Stanford
- [SuperOffload](https://arxiv.org/abs/2510.21755): Unleashing the Power of Large-Scale LLM Training on Superchips | ASPLOS' 26
- [AutoSP](https://arxiv.org/abs/2604.27089): Unlocking Long-Context LLM Training via Compiler-Based Sequence Parallelism | ICLR' 26
- [SYMI](https://arxiv.org/abs/2504.19925): Efficient Mixture-of-Experts Training via Model and Optimizer State Decoupling | NSDI' 26
- [Tessera](https://www.usenix.org/conference/osdi26/presentation/hu-weifang): A Holistic Pipeline Parallelism Framework for Trillion-Parameter Heterogeneous MoE Training | OSDI' 26
- [Hetu v2](https://www.usenix.org/conference/osdi26/presentation/li-haoyang): A General and Scalable Deep Learning System with Hierarchical and Heterogeneous SPMD Annotations | OSDI' 26
- [Syncopate](https://www.usenix.org/conference/osdi26/presentation/qiang): Efficient Multi-GPU AI Kernels via Automatic Chunk-Centric Compute-Communication Overlap | OSDI' 26
- [Teaching the Old Dog New Tricks](https://www.usenix.org/conference/osdi26/presentation/chen-luofan): Building Efficient Data Pipelines for Large-Scale LLM Pre-Training | OSDI' 26
- [Cocoon](https://www.usenix.org/conference/osdi26/presentation/kim-donghwan): A System Architecture for Differentially Private Training with Correlated Noises | OSDI' 26
- [Heterogeneity at Hyperscale](https://www.usenix.org/conference/osdi26/presentation/li-suyi): Characterization and Scheduling of Large Production AI Clusters at Alibaba | OSDI' 26
- [Quota Marketplace](https://www.usenix.org/conference/osdi26/presentation/sivan): Dynamic Pricing for Efficient Allocation of ML Training Resources | OSDI' 26


#### Systems for Post-training / RLHF

<details>
<summary><b>Before 2024</b></summary>

- [An Adaptive Placement and Parallelism Framework for Accelerating RLHF Training](https://arxiv.org/pdf/2312.11819) | Ant
- [Di-PS](https://www.usenix.org/conference/nsdi26/presentation/li-shengwei): System-Algorithm Co-Design for Asynchronous and Heterogeneous Cross-cluster LLM Training at Scale | NSDI' 26
- [HeteCCL](https://www.usenix.org/conference/nsdi26/presentation/hei): Synthesizing Near-Optimal Collective Communication Schedules for Heterogeneous GPU Clusters | NSDI' 26
- [FAST](https://www.usenix.org/conference/nsdi26/presentation/lei-yiran): An Efficient Scheduler for All-to-All GPU Communication | NSDI' 26
- [CrystalLLM](https://doi.org/10.1145/3830418.3843852): Faithful LLM Training Emulation with a Few GPUs | SOSP' 26
- [UBEP](https://arxiv.org/abs/2607.06202): Re-architecting Expert Parallelism Communication Library for Production Superpods | Huawei | SIGCOMM' 26
- [Architecting for Hardware Diversity](https://arxiv.org/abs/2610.22230): Meta's End-to-End Co-Design for High-Performance AI Training on AMD GPUs (recommendation model case study) | Meta | MICRO' 26
- [Factored Gossip DiLoCo](https://arxiv.org/abs/2606.22768): Reducing Blocking Communication in DiLoCo | ICML' 26
- [DMuon](https://arxiv.org/abs/2606.27153): Efficient Distributed Muon Training with Near-Adam Overhead
- [Libra](https://arxiv.org/abs/2607.23250): Taming Attention Workload Skew in Long-Context LLM Training with Bounded Sequence Pool
- [StrataCL](https://arxiv.org/abs/2607.26444): Fabric-Native Communication Library for Production Supernodes
- [Flattening Every Memory Peak in Long-Context Mixture-of-Experts Training](https://arxiv.org/abs/2609.14306): Bounding expert dispatch, vocabulary projection, checkpoint-boundary, and optimizer-state memory | Salesforce
- [Mixture-of-Kittens](https://arxiv.org/abs/2609.36070): MoE Megakernel for Training on NVL72s
- [MegaFlux](https://arxiv.org/abs/2610.00671): Skew-Resilient MoE Megakernels via Pipelined Expert Replication
- [BaGuaLu-2](https://arxiv.org/abs/2610.23064): Taming Dynamic Memory Fluctuation for Efficient MoE Model Training over 10,000 GPUs
- [Generalized Tensor Parallelism](https://arxiv.org/abs/2611.32057): Unifying data, tensor, sequence, context parallelism and FSDP for Trillion-Parameter LLM Training at 10+ EFLOP/s
- [NexTron](https://arxiv.org/abs/2612.20313): RAM-centric training engine that keeps persistent model states in host memory | Physion Labs
- [ETH](https://www.usenix.org/conference/nsdi27/presentation/yu-mianjie): Data-Balanced Heterogeneous Pipeline Parallelism for Training Large Models | NSDI' 27
- [Asynchrony-Resilient Collective Communication for Distributed Deep Learning](https://www.usenix.org/conference/nsdi27/presentation/yang-yifan) | NSDI' 27
- [AICCL](https://www.usenix.org/conference/nsdi27/presentation/liu-ximeng): Pushing the Quality-Scalability-Flexibility Frontier in Collective Communication via Learning | NSDI' 27
- [NVIDIA Spectrum-X](https://www.usenix.org/conference/nsdi27/presentation/khashab): Hardware-Accelerated Multiplane Networking for Large-Scale AI Training | NSDI' 27

</details>

<details>
<summary><b>2024</b></summary>

- [Ymir:](https://tianweiz07.github.io/Papers/24-ics-2.pdf) A Scheduler for Foundation Model Fine-tuning Workloads in Datacenters | ICS' 24
- [HybridFlow](https://arxiv.org/pdf/2409.19256): A Flexible and Efficient RLHF Framework
- [ReaLHF](https://arxiv.org/html/2406.14088v1): Optimized RLHF Training for Large Language Models through Parameter Reallocation
- [NeMo-Aligner](https://arxiv.org/pdf/2405.01481): Scalable Toolkit for Efficient Model Alignment | Nvidia

</details>

<details>
<summary><b>2025</b></summary>

- [RLHFuse](https://arxiv.org/abs/2409.13221): Efficient RLHF Training for Large Language Models with Inter- and Intra-Stage Fusion | NSDI'25
- [Systems Opportunities for LLM Fine-Tuning using Reinforcement Learning](https://dl.acm.org/doi/pdf/10.1145/3721146.3721944)
- [AReaL](https://arxiv.org/pdf/2505.24298): A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning | [Code](https://github.com/inclusionAI/AReaL) | Ant
- [StreamRL](https://arxiv.org/abs/2504.15930): Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation
- [RL-Factory](https://github.com/Simple-Efficient/RL-Factory): Train your Agent model via our easy and efficient framework
- [PLoRA](https://arxiv.org/pdf/2508.02932): Efficient LoRA Hyperparameter Tuning for Large Models
- [History Rhymes](https://arxiv.org/abs/2508.18588): Accelerating LLM Reinforcement Learning with RhymeRL
- [APRIL](https://arxiv.org/abs/2509.18521): Active Partial Rollouts in Reinforcement Learning to tame long-tail generation
- [Seer](https://arxiv.org/abs/2511.14617): Online Context Learning for Fast Synchronous LLM Reinforcement Learning | OSDI' 26
- [SkyRL-Agent](https://arxiv.org/abs/2511.16108): Efficient RL Training for Multi-turn LLM Agent

</details>

**2026**
- [Laminar](https://arxiv.org/abs/2510.12633): A Scalable Asynchronous RL Post-Training Framework | EuroSys' 26
- [LoRAFusion](https://dl.acm.org/doi/10.1145/3767295.3769331): Efficient LoRA Fine-Tuning for LLMs | EuroSys' 26
- [HetRL](https://arxiv.org/abs/2512.12476): Efficient Reinforcement Learning for LLMs in Heterogeneous Environments | MLSys' 26
- [ReSpec](https://arxiv.org/abs/2510.26475): Towards Optimizing Speculative Decoding in Reinforcement Learning Systems | MLSys' 26
- [Beat the Long Tail: Distribution-Aware Speculative Decoding for Reinforcement Learning](https://mlsys.org/virtual/2026/oral/3766) | MLSys' 26
- [FLoRIST: Federated Low-Rank Adaptation with Random Subspaces for LLMs](https://mlsys.org/virtual/2026/poster/3617) | MLSys' 26
- [Taming the Long-Tail](https://arxiv.org/abs/2511.16665): Efficient Reasoning RL Training with an Adaptive Drafter | ASPLOS' 26
- [Aurora](https://arxiv.org/abs/2602.06932): When RL Meets Adaptive Speculative Training — A Unified Training-Serving System
- [AstraFlow](https://arxiv.org/abs/2605.15565): Dataflow-Oriented Reinforcement Learning for Agentic LLMs | CMU
- [RLBoost](https://arxiv.org/abs/2510.19225): Harvesting Preemptible Cloud Resources for Cost-Efficient Reinforcement Learning on LLMs | NSDI' 26
- [Weave](https://www.usenix.org/conference/osdi26/presentation/wu-tianyuan): Efficient Co-Scheduling for Disaggregated RL Post-Training | OSDI' 26
- [RLinf](https://www.usenix.org/conference/osdi26/presentation/yu-chao): Flexible and Efficient Large-Scale Reinforcement Learning via Macro-to-Micro Flow Transformation | OSDI' 26
- [DynaRL](https://www.usenix.org/conference/osdi26/presentation/wang-yuanqing): Flexible and Dynamic Scheduling of Large-Scale Reinforcement Learning Training | OSDI' 26
- [RollArt](https://www.usenix.org/conference/osdi26/presentation/gao): Disaggregated Multi-Task Agentic RL Training at Scale | OSDI' 26

#### Fault Tolerance / Straggler Mitigation

<details>
<summary><b>Before 2024</b></summary>

- [Oobleck:](https://arxiv.org/abs/2309.08125) Resilient Distributed Training of Large Models Using Pipeline Templates | SOSP' 23
- [GEMINI:](https://dl.acm.org/doi/10.1145/3600006.3613145) Fast Failure Recovery in Distributed Training with In-Memory Checkpoints | SOSP' 23
- [RollPacker](https://www.usenix.org/conference/nsdi26/presentation/gao-wei): Taming Long-Tail Rollouts for RL Post-Training with Tail Batching | NSDI' 26
- [DistRS](https://www.usenix.org/conference/nsdi26/presentation/zhu-ruidong): Disaggregated Reward Service for RLVR with Batch-Level Constraint | NSDI' 26
- [MuxTune](https://www.usenix.org/conference/nsdi26/presentation/xue-chunyu): Efficient Multi-Task LLM Fine-Tuning in Multi-Tenant Datacenters via Spatial-Temporal Backbone Multiplexing | NSDI' 26
- [TensorHub](https://doi.org/10.1145/3830418.3843859): Scalable and Elastic Weight Transfer for LLM RL Training | ByteDance | SOSP' 26
- [PrefixFlow](https://arxiv.org/abs/2606.01143): Training-Time KV Caching for Schedule-Level Prefix Reuse in LLM RL Training | ATC' 26
- [Polar](https://arxiv.org/abs/2605.24220): Rollout framework for scalable asynchronous agentic RL over arbitrary agent harnesses
- [Libra](https://arxiv.org/abs/2606.03077): Efficient Resource Management for Agentic RL Post-Training
- [AsyncOPD](https://arxiv.org/abs/2606.24143): A systematic study of staleness in asynchronous on-policy distillation | FuriosaAI
- [SAO](https://arxiv.org/abs/2607.07508): Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning | Z.ai
- [The Rollout Infrastructure Tax in Coding-Agent Reinforcement Learning](https://arxiv.org/abs/2607.01415): Comparing containers, hosted sandboxes, Kubernetes, and cloud VMs as rollout substrates
- [SLAI T-Rex](https://arxiv.org/abs/2607.20145): Full-Parameter Post-training of the DeepSeek-V4 Family on Ascend SuperPOD
- [AReaL-DTE](https://arxiv.org/abs/2608.00455): Sparse Policy-Weight Transfer for Online Agentic Reinforcement Learning
- [TideRL](https://arxiv.org/abs/2608.10402): Boosting Agentic RL Goodput with Readiness-Aware Scheduling
- [psRL](https://arxiv.org/abs/2608.25683): Efficient Training for Agentic AI via Training-Time Prefix Sharing
- [HARTS](https://arxiv.org/abs/2608.28158): A Prefix-Sharing Training System for Agentic RL with Hybrid-Attention Models
- [Online Draft Co-Training](https://arxiv.org/abs/2609.07108): Keeping speculative drafters aligned in Large-Scale, Long-Context RL Post-Training (NeMo-RL) | NVIDIA
- [Miles v0.1](https://arxiv.org/abs/2609.08368): Production-Level Post-Training on SGLang rollouts with Megatron-LM/FSDP trainers | RadixArk
- [WeightBridge](https://arxiv.org/abs/2609.25442): An Efficient Weight Transfer Library for Reinforcement Learning
- [QwenGyre](https://arxiv.org/abs/2609.33848): An Elastic Reinforcement Learning Framework for Training xLong-Horizon Agents | Alibaba
- [Nereus](https://arxiv.org/abs/2609.34645): Adaptive Parallelism for LLM Post-Training
- [VenusRL](https://arxiv.org/abs/2610.03286): A Fully Disaggregated Agentic RL System with Priority Scheduling and Scalable Interaction
- [NeMo-DCR](https://arxiv.org/abs/2610.08430): Bit-Exact Delta-Compressed Refit for Scalable Agentic RL at Trillion-Parameter Scale | NVIDIA
- [CTRL](https://arxiv.org/abs/2611.27119): Concurrent Training and Rollout for LLM Reinforcement Learning via GPU Co-Residency
- [KTransformers-FineTune](https://arxiv.org/abs/2612.13730): Layout-Aware and Schedule-Optimized Heterogeneous CPU-GPU MoE Fine-Tuning | KVCache.ai
- [Stochastic Rounding Enables End-to-End Low-Precision Asynchronous RL](https://arxiv.org/abs/2612.18291): RL post-training entirely in the low-precision release format
- [IsoExec](https://arxiv.org/abs/2612.27534): Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems
- [Hold On Loosely](https://www.usenix.org/conference/nsdi27/presentation/ruan): Fast, Fault-Tolerant, and Cost-Efficient Reinforcement Learning over Decentralized Network | NSDI' 27

</details>

<details>
<summary><b>2024</b></summary>

- [FALCON](https://arxiv.org/abs/2410.12588): Pinpointing and Mitigating Stragglers for Large-Scale Hybrid-Parallel Training
- [Malleus](https://arxiv.org/abs/2410.13333): Straggler-Resilient Hybrid Parallel Training of Large-scale Models via Malleable Data and Model Parallelization
- [Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](https://arxiv.org/abs/2408.14158) | DeepSeek SC' 24
- [Lazarus: Resilient and Elastic Training of Mixture-of-Experts Models with Adaptive Expert Placement](https://arxiv.org/pdf/2407.04656)
- [ByteCheckpoint:](https://arxiv.org/abs/2407.20143) A Unified Checkpointing System for LLM Development
- [ReCycle](https://arxiv.org/pdf/2405.14009): Resilient Training of Large DNNs using Pipeline Adaptation | SOSP' 24
- [Minder](https://arxiv.org/pdf/2411.01791): Faulty Machine Detection for Large-scale Distributed Model Training | THU
- [TrainMover](https://arxiv.org/pdf/2412.12636): An Interruption-Resilient Runtime for ML Training | Alibaba, OSDI' 26

</details>

<details>
<summary><b>2025</b></summary>

- [The Streaming Batch Model for Efficient and Fault-Tolerant Heterogeneous Execution](https://arxiv.org/pdf/2501.12407)
- [Characterizing GPU Resilience and Impact on AI/HPC Systems](https://arxiv.org/abs/2503.11901) | UIUC
- [Understanding Stragglers in Large Model Training Using What-if Analysis](https://arxiv.org/abs/2505.05713) | OSDI' 25
- [BitSnap](https://arxiv.org/abs/2511.12376): Checkpoint Sparsification and Quantization in LLM Training

</details>

**2026**
- [GoCkpt](https://arxiv.org/abs/2511.07035): Gradient-Assisted Multi-Step Overlapped Checkpointing for Efficient LLM Training | PPoPP' 26
- [Handling Network Faults in Distributed AI Training: Failover is Now an Option](https://dl.acm.org/doi/10.1145/3767295.3769322) | EuroSys' 26
- [GUARD: Scalable Straggler Detection and Mitigation in LLM Training](https://mlsys.org/virtual/2026/poster/3608) | MLSys' 26
- [Sparse Checkpointing for Fast and Reliable MoE Training (MoEvement)](https://arxiv.org/abs/2412.15411): In-Memory Sparse Checkpointing and Localized Recovery | NSDI' 26
- [SDCs in the Wild](https://www.usenix.org/conference/osdi26/presentation/zheng): Characterizing and Diagnosing SDC-Defective GPUs in Production LLM Training | OSDI' 26
- [Safeguarding LLM Training at Scale](https://www.usenix.org/conference/osdi26/presentation/lei): Online SDC Detection and Insights from 35 Million GPU Hours | OSDI' 26
- [OpGuard](https://www.usenix.org/conference/osdi26/presentation/zhou-ziming): Bitwise Alignment for Precise and General Debugging of Production LLM Training | OSDI' 26
- [RobustRL](https://www.usenix.org/conference/osdi26/presentation/chen-zhenqian): Role-Based Fault Tolerance System for RL Post-Training | OSDI' 26


### Serving
#### LLM serving

<details>
<summary><b>Before 2024</b></summary>

- [Orca](https://www.usenix.org/conference/osdi22/presentation/yu): A Distributed Serving System for Transformer-Based Generative Models | OSDI'22
- [Response Length Perception and Sequence Scheduling: An LLM-Empowered LLM Inference Pipeline](https://arxiv.org/abs/2305.13144) | NUS
- [Efficiently Scaling Transformer Inference](https://arxiv.org/pdf/2211.05102.pdf) | MLSys' 23
- [Flover](https://arxiv.org/pdf/2305.13484.pdf): A Temporal Fusion Framework for Efficient Autoregressive Model Parallel Inference
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/pdf/2205.14135.pdf)
- [DeepSpeed Inference](https://arxiv.org/abs/2207.00032) : Enabling Efficient Inference of Transformer Models at Unprecedented Scale.
- [TurboTransformers](https://arxiv.org/pdf/2010.05680.pdf): An Efficient GPU Serving System For Transformer Models
- [FlexGen](https://arxiv.org/abs/2303.06865): High-throughput Generative Inference of Large Language Models with a Single GPU | ICML' 23
- [MPCFormer](https://arxiv.org/pdf/2211.01452.pdf) : fast, performant, and private transformer inference with MPC | ICLR'23
- [POLCA](https://arxiv.org/abs/2308.12908): Power Oversubscription in LLM Cloud Providers | Microsoft
- [SARATHI](https://arxiv.org/abs/2308.16369): Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills | Microsoft
- [AttMemo](https://arxiv.org/pdf/2301.09262.pdf): Accelerating Self-Attention with Memoization on Big Memory Systems
- [vLLM](https://vllm.ai/): Easy, Fast, and Cheap LLM Serving with PagedAttention | SOSP' 23
- [Tabi](https://dl.acm.org/doi/pdf/10.1145/3552326.3587438): An Efficient Multi-Level Inference System for Large Language Models | EuroSys' 23
- [AutoGen](https://arxiv.org/abs/2308.08155): Enabling Next-Gen LLM Applications via Multi-Agent Conversation | Microsoft
- [FlashDecoding++](https://arxiv.org/pdf/2311.01282.pdf): Faster Large Language Model Inference on GPUs | Tsinghua
- [DeepSpeed-MII](https://github.com/microsoft/DeepSpeed-MII): Model Implementations for Inference (MII) ｜ Microsoft
- [SuperServe:](https://arxiv.org/pdf/2312.16733.pdf) Fine-Grained Inference Serving for Unpredictable Workloads
- [Attack of the Bubbles](https://www.usenix.org/conference/nsdi26/presentation/wu-tianyuan): Straggler-Resilient Pipeline Parallelism for Large Model Training | NSDI' 26
- [EROICA](https://www.usenix.org/conference/nsdi26/presentation/guan-yu): Online Performance Troubleshooting for Large-scale Model Training | NSDI' 26
- [FLARE](https://www.usenix.org/conference/nsdi26/presentation/cui): Anomaly Diagnostics for Divergent LLM Training in GPU Clusters of Thousand-Plus Scale | NSDI' 26
- [Anchor](https://doi.org/10.1145/3830418.3843892): Mitigating GPU Shallow Disruptions with Decoupled Memory | SOSP' 26
- [Plumbline](https://arxiv.org/abs/2611.13393): When the Loss Lies, Validating LLM Training Correctly | Amazon
- [NDB](https://www.usenix.org/conference/nsdi27/presentation/wu-hao): Practical Network Failure Debugger for Production LLM Training | NSDI' 27
- [R2CC](https://www.usenix.org/conference/nsdi27/presentation/wang-wei): Reliable and Resilient Collective Communication for Distributed Learning | NSDI' 27

</details>

<details>
<summary><b>2024</b></summary>

- [FlashAttention-3:](https://tridao.me/blog/2024/flash3/) Fast and Accurate Attention with Asynchrony and Low-precision
- [Flash-LLM](https://arxiv.org/pdf/2309.10285v1.pdf): Enabling Cost-Effective and Highly-Efficient Large Generative Model Inference with Unstructured Sparsity | VLDB' 24
- [Punica](https://arxiv.org/abs/2310.18547): Multi-Tenant LoRA Serving | MLSys' 24
- [S-LoRA](https://arxiv.org/abs/2311.03285): Serving Thousands of Concurrent LoRA Adapters | MLSys' 24
- [SpotServe](https://arxiv.org/abs/2311.15566): Serving Generative Large Language Models on Preemptible Instances | CMU
- [Fairness in Serving Large Language Models](https://arxiv.org/abs/2401.00588) | OSDI' 24
- [Infinite-LLM](https://arxiv.org/abs/2401.02669): Efficient LLM Service for Long Context with DistAttention and Distributed KVCache
- [CaraServe](https://arxiv.org/abs/2401.11240): CPU-Assisted and Rank-Aware LoRA Serving for Generative LLM Inference
- [DistServe](https://arxiv.org/abs/2401.09670): Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving| OSDI' 24
- [Inference without Interference](https://arxiv.org/abs/2401.11181): Disaggregate LLM Inference for Mixed Downstream Workloads
- [APIServe](https://arxiv.org/pdf/2402.01869.pdf): Efficient API Support for Large-Language Model Inferencing
- [FlexLLM](https://arxiv.org/abs/2402.18789): Token-Level Co-Serving of LLM Inference and Finetuning with SLO Guarantees | NSDI' 26
- [DéjàVu](https://arxiv.org/abs/2403.01876): KV-cache Streaming for Fast, Fault-tolerant Generative LLM Serving
- [Optimizing LLM Queries in Relational Workloads](https://arxiv.org/abs/2403.05821) | UCB
- [AttentionStore:](https://arxiv.org/pdf/2403.19708.pdf) Cost-effective Attention Reuse across Multi-turn Conversations in Large Language Model Serving | NUS
- [MuxServe:](https://arxiv.org/abs/2404.02015) Flexible Multiplexing for Efficient Multiple LLM Serving
- [LoongServe:](https://arxiv.org/pdf/2404.09526.pdf) Efficiently Serving Long-context Large Language Models with Elastic Sequence Parallelism | SOSP' 24
- [RAGCache:](https://arxiv.org/abs/2404.12457) Efficient Knowledge Caching for Retrieval-Augmented Generation | PKU
- [Andes:](https://arxiv.org/abs/2404.16283) Defining and Enhancing Quality-of-Experience in LLM-Based Text Streaming Services | Umich
- [BlockLLM:](https://arxiv.org/abs/2404.18322) Multi-tenant Finer-grained Serving for Large Language Models
- [vAttention:](https://arxiv.org/abs/2405.04437) Dynamic Memory Management for Serving LLMs without PagedAttention
- [Helix](https://arxiv.org/abs/2406.01566): Distributed Serving of Large Language Models via Max-Flow on Heterogeneous GPUs | CMU
- [Eloquent](https://arxiv.org/pdf/2401.12961v2): A More Robust Transmission Scheme for LLM Token Streaming | NAIC' 24
- [Optimizing Speculative Decoding for Serving Large Language Models Using Goodput](https://arxiv.org/abs/2406.14066v1) | UCB
- [Enabling Elastic Model Serving with MultiWorld](https://arxiv.org/html/2407.08980v1) | Cisco Research
- [Prepacking](https://arxiv.org/abs/2404.09529): A Simple Method for Fast Prefilling and Increased Throughput in Large Language Models
- [NanoFlow](https://arxiv.org/abs/2408.12757): Towards Optimal Large Language Model Serving Throughput
- [Responsive ML inference in multi-tenanted environments using AQUA](https://arxiv.org/abs/2407.21255)
- [One Queue Is All You Need](https://arxiv.org/abs/2407.00047): Resolving Head-of-Line Blocking in Large Language Model Serving
- [MemServe](https://arxiv.org/abs/2406.17565): Context Caching for Disaggregated LLM Serving with Elastic Memory Pool
- [dLoRA: Dynamically Orchestrating Requests and Adapters for LoRA LLM Serving](https://www.usenix.org/conference/osdi24/presentation/wu-bingyang) | OSDI' 24
- [Llumnix](https://www.usenix.org/conference/osdi24/presentation/sun-biao): Dynamic Scheduling for Large Language Model Serving | OSDI' 24
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) | OSDI' 24
- [InfiniGen](https://www.usenix.org/conference/osdi24/presentation/lee): Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management
- [ServerlessLLM: Low-Latency Serverless Inference for Large Language Models](https://www.usenix.org/conference/osdi24/presentation/fu) | OSDI' 24
- [CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving](https://dl.acm.org/doi/10.1145/3651890.3672274) | SIGCOMM' 24
- [Preble](https://arxiv.org/abs/2407.00023): Efficient Distributed Prompt Scheduling for LLM Serving
- [Mnemosyne](https://arxiv.org/abs/2409.17264): Parallelization Strategies for Efficiently Serving Multi-Million Context Length LLM Inference Requests Without Approximations
- [ConServe](https://arxiv.org/html/2410.01228v1): Harvesting GPUs for Low-Latency and High-Throughput Large Language Model Serving
- [BlockLLM](https://arxiv.org/abs/2404.18322): Multi-tenant Finer-grained Serving for Large Language Models
- [Context Parallelism for Scalable Million-Token Inference](https://arxiv.org/abs/2411.01783)
- [Pie](https://arxiv.org/abs/2411.09317): Pooling CPU Memory for LLM Inference
- [NEO](https://arxiv.org/abs/2411.01142): Saving GPU Memory Crisis with CPU Offloading for Online LLM Inference
- [FastSwitch](https://arxiv.org/abs/2411.18424): Optimizing Context Switching Efficiency in Fairness-aware Large Language Model Serving
- [Flash Communication](https://arxiv.org/abs/2412.04964): Reducing Tensor Parallelization Bottleneck for Fast Large Language Model Inference
- [Fast Inference for Augmented Large Language Models](https://arxiv.org/abs/2410.18248)
- [A System for Microserving of LLMs](https://arxiv.org/abs/2412.12488) | CMU
- [TokenFlow](files/sjtu-plagiarism-report.pdf): Responsive LLM Text Streaming Serving under Request Burst via Preemptive Scheduling | Plagiarism

</details>

<details>
<summary><b>2025</b></summary>

- [SageAttention](https://arxiv.org/pdf/2410.02367): Accurate 8-Bit Attention for Plug-and-play Inference Acceleration | ICLR 2025
- [SageAttention2](https://arxiv.org/pdf/2411.10958): Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization | ICML 2025
- [SageAttention3](https://arxiv.org/pdf/2505.11594): SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training | NeurIPS 2025 spotlight
- [SageAttention2++](https://arxiv.org/abs/2505.21136): SageAttention2++: A More Efficient Implementation of SageAttention2 | ICML ES-FoMo Workshop 2025
- [FlashInfer](https://arxiv.org/abs/2501.01005): Efficient and Customizable Attention Engine for LLM Inference Serving
- [iServe](https://arxiv.org/abs/2501.13111) : An Intent-based Serving System for LLMs| UT Austin
- [Locality-aware Fair Scheduling in LLM Serving](https://arxiv.org/abs/2501.14312) | UCB
- [Towards Efficient Large Multimodal Model Serving](https://arxiv.org/abs/2502.00937) | MSFT
- [DeltaZip: Efficient Serving of Multiple Full-Model-Tuned LLMs](https://anakli.inf.ethz.ch/papers/deltazip.pdf)
- [PIM Is All You Need](https://arxiv.org/abs/2502.07578): A CXL-Enabled GPU-Free System for Large Language Model Inference | ASPLOS' 25
- [λScale](https://arxiv.org/abs/2502.09922): Enabling Fast Scaling for Serverless Large Language Model Inference
- [AIBrix: Towards Scalable and Cost-Effective LLM Inference Infrastructure](https://github.com/vllm-project/aibrix/blob/main/docs/paper/AIBrix_White_Paper_0219_2025.pdf) | vLLM
- [Serving Models, Fast and Slow:Optimizing Heterogeneous LLM Inferencing Workloads at Scale](https://arxiv.org/abs/2502.14617)
- [Make LLM Inference Affordable to Everyone: Augmenting GPU Memory with NDP-DIMM](https://arxiv.org/abs/2502.16963)
- [Jenga](https://arxiv.org/abs/2503.18292): Effective Memory Management for Serving LLM with Heterogeneity
- [AQUA](https://arxiv.org/abs/2407.21255) : Network-Accelerated Memory Offloading for LLMs in Scale-Up GPU Domains | ASPLOS 2025
- [MegaScale-Infer](https://arxiv.org/pdf/2504.02263): Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism | Bytedance
- [Towards End-to-End Optimization of LLM-based Applications with Ayo](https://dl.acm.org/doi/10.1145/3676641.3716278) | ASPLOS '25
- [CacheBlend](https://dl.acm.org/doi/10.1145/3689031.3696098) : Fast Large Language Model Serving for RAG with Cached Knowledge Fusion | EuroSys' 25 (Best Paper)
- [ThunderServe](https://arxiv.org/pdf/2502.09334): High-performance and Cost-efficient LLM Serving in Cloud Environments | MLSys' 25
- [SLOs-Serve](https://arxiv.org/abs/2504.08784): Optimized Serving of Multi-SLO LLMs
- [JITServe (formerly Tempo)](https://arxiv.org/abs/2504.20068): SLO-aware LLM Serving with Imprecise Request Information | NSDI' 26
- [Hogwild! Inference](https://arxiv.org/abs/2504.06261): Parallel LLM Generation via Concurrent Attention
- [Prism](https://arxiv.org/pdf/2505.04021): Cost-Efficient Multi-LLM Serving via GPU Memory Ballooning | UCLA, OSDI' 26
- [RetroInfer](https://arxiv.org/abs/2505.02922): A Vector-Storage Approach for Scalable Long-Context LLM Inference
- [Efficient Serving of LLM Applications with Probabilistic Demand Modeling](https://arxiv.org/abs/2506.14851)
- [eLLM](https://arxiv.org/abs/2506.14851) : Elastic Memory Management Framework for Efficient LLM Serving
- [DiSCo](https://arxiv.org/abs/2502.11417v2): Device-Server Collaborative LLM-Based Text Streaming Services
- [DynaServe](https://arxiv.org/abs/2504.09285): Unified and Elastic Execution for Dynamic Disaggregated LLM Serving
- [HyGen](https://arxiv.org/pdf/2501.14808): Efficient LLM Serving via Elastic Online-Offline Request Co-location
- [WaferLLM: A Wafer‑Scale LLM Inference System](https://arxiv.org/abs/2502.04563) | OSDI 25
- [BlitzScale: Fast and Live Large Model Autoscaling with O(1) Host Caching](https://arxiv.org/abs/2412.17246) | OSDI 25
- [Nexus](https://arxiv.org/abs/2507.06608v2): Taming Throughput-Latency Tradeoff in LLM Serving via Efficient GPU Sharing
- [Taming the Chaos](https://arxiv.org/abs/2508.19559): Coordinated Autoscaling for Heterogeneous and Disaggregated LLM Inference | Seed
- [TokenLake](https://arxiv.org/abs/2508.17219): A Unified Segment-level Prefix Cache Pool for Fine-grained Elastic Long-Context LLM Serving
- [Expert-as-a-Service](https://arxiv.org/abs/2509.17863): Towards Efficient, Scalable, and Robust Large-scale MoE Serving
- [Shift Parallelism](https://arxiv.org/pdf/2509.16495): Low-Latency, High-Throughput LLM Inference for Dynamic Workloads
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- [Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826): Ensuring deterministic inference across different tensor parallelism configurations
- [The Cost of Dynamic Reasoning: Demystifying AI Agents and Test-Time Scaling from an AI Infrastructure Perspective](https://arxiv.org/abs/2506.04301)
- [Barbarians at the Gate: How AI is Upending Systems Research](https://arxiv.org/pdf/2510.06189)
- [Mercury: Unlocking Multi-GPU Operator Optimization for LLMs via Remote Memory Scheduling](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [DiffKV: Differentiated Memory Management for Large Language Models with Parallel KV Compaction](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Pie: A Programmable Serving System for Emerging LLM Applications](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Aegaeon: Effective GPU Pooling for Concurrent LLM Serving on the Market](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Jenga: Effective Memory Management for Serving LLM with Heterogeneity](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [IC-Cache: Efficient Large Language Model Serving via In-context Caching](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [PrefillOnly: An Inference Engine for Prefill-only Workloads in Large Language Model Applications](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [The ML.ENERGY Benchmark](https://arxiv.org/abs/2505.06371): Toward Automated Inference Energy Measurement and Optimization | NeurIPS' 25
- [Serve Programs, Not Prompts](https://arxiv.org/abs/2510.25412): Efficient LLM serving system for structured program execution
- [Continuum](https://arxiv.org/abs/2511.02230): Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live
- [BestServe](https://arxiv.org/abs/2506.05871): Serving Strategies with Optimal Goodput in Collocation and Disaggregation Architectures
- [Online Scheduling for LLM Inference with KV Cache Constraints](https://arxiv.org/abs/2502.07115): Optimal Batching and Scheduling for KV Cache-Constrained Inference

</details>

**2026**
- [TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference](https://arxiv.org/abs/2505.11329) | [Code](https://github.com/microsoft/tokenweave) | MLSys' 26
- [AIConfigurator](https://arxiv.org/abs/2601.06288): Lightning-Fast Configuration Optimization for Multi-Framework LLM Serving
- [SuperInfer](https://arxiv.org/abs/2601.20309): SLO-Aware Rotary Scheduling and Memory Management for LLM Inference on Superchips | MLSys' 26
- [Scaling Up Efficient Small Language Models Serving](https://arxiv.org/abs/2510.22101): Serving and Deployment for Semantic Job Search | MLSys' 26
- [OptiKIT](https://arxiv.org/abs/2601.20408): Meeting SLOs, Slashing Hours - Automated Enterprise LLM Optimization | MLSys' 26
- [BlendServe](https://dl.acm.org/doi/abs/10.1145/3779212.3790133): Optimizing Offline Inference for Auto-regressive Large Models with Resource-aware Batching | ASPLOS' 26
- [SwiftSpec](https://dl.acm.org/doi/abs/10.1145/3779212.3790246): Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding with Disaggregated Pipeline and Fused Kernels | ASPLOS' 26
- [MuxWise](https://dl.acm.org/doi/abs/10.1145/3779212.3790236): Towards High-Goodput LLM Serving with Prefill-decode Multiplexing | ASPLOS' 26
- [MoEless](https://arxiv.org/abs/2603.06350): Efficient MoE LLM Serving via Serverless Computing
- [BiScale](https://arxiv.org/abs/2602.18755): Energy-Efficient Disaggregated LLM Serving via Phase-Aware Placement and DVFS
- [Harvest](https://arxiv.org/abs/2602.00328): Opportunistic Peer-to-Peer GPU Caching for LLM Inference
- [MineDraft](https://arxiv.org/abs/2603.18016): A Framework for Batch Parallel Speculative Decoding — overlaps drafting and verification across two batches, hiding draft latency. Up to +75% throughput, -39% latency. Integrated into vLLM. | NUS & MIT
- [Foundry](https://arxiv.org/abs/2604.06664): Template-Based CUDA Graph Context Materialization for Fast LLM Serving Cold Start
- [AdaServe](https://arxiv.org/abs/2501.12162): Accelerating Multi-SLO LLM Serving with SLO-Customized Speculative Decoding | EuroSys' 26
- [FlexPipe](https://arxiv.org/abs/2510.11938): Adapting Dynamic LLM Serving Through Inflight Pipeline Refactoring in Fragmented Serverless Clusters | EuroSys' 26
- [Taming Latency-Memory Trade-Off in MoE-Based LLM Serving via Fine-Grained Expert Offloading](https://dl.acm.org/doi/10.1145/3767295.3769319) | EuroSys' 26
- [KunServe](https://arxiv.org/abs/2412.18169): Parameter-centric Memory Management for Efficient Memory Overloading Handling in LLM Serving | EuroSys' 26
- [AdaGen](https://dl.acm.org/doi/10.1145/3767295.3769345): Workload-Adaptive Cluster Scheduler for Latency-Optimal LLM Inference Serving | EuroSys' 26
- [SkyWalker](https://arxiv.org/abs/2505.24095): A Locality-Aware Cross-Region Load Balancer for LLM Inference | EuroSys' 26
- [High Throughput and Low Latency LLM Serving via Adaptive KV Caching](https://dl.acm.org/doi/10.1145/3767295.3803570) | EuroSys' 26
- [PARD](https://dl.acm.org/doi/10.1145/3767295.3803581): Enhancing Goodput for Inference Pipeline via Proactive Request Dropping | EuroSys' 26
- [PiLLM](https://dl.acm.org/doi/10.1145/3767295.3769393): Resource-Efficient LLM Inference Using Workload Prediction | EuroSys' 26
- [Automated End-to-End Model Serving with Cooperative Compilation and Scheduling](https://dl.acm.org/doi/10.1145/3767295.3769392) | EuroSys' 26
- [MFS](https://dl.acm.org/doi/10.1145/3767295.3769355): An Efficient Model Family Serving System for LLMs | EuroSys' 26
- [CRAFT](https://arxiv.org/abs/2603.28768): Cost-aware Expert Replica Allocation with Fine-Grained Layerwise Estimations for Efficient MoE Serving | MLSys' 26
- [MorphServe](https://arxiv.org/abs/2506.02006): Efficient and Workload-Aware LLM Serving via Runtime Quantized Layer Swapping and KV Cache Resizing | MLSys' 26
- [FlexiCache](https://arxiv.org/abs/2511.00868): Leveraging Temporal Stability of Attention Heads for Efficient KV Cache Management | MLSys' 26
- [Kitty](https://arxiv.org/abs/2511.18643): Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost | MLSys' 26
- [SkipKV](https://arxiv.org/abs/2512.07993): Selective Skipping of KV Generation and Storage for Efficient Inference with Large Reasoning Models | MLSys' 26
- [BOute](https://arxiv.org/abs/2602.10729): Cost-Efficient LLM Serving with Heterogeneous LLMs and GPUs via Multi-Objective Bayesian Optimization | MLSys' 26
- [From Tokens to Layers](https://arxiv.org/abs/2510.08055): Redefining Stall-Free Scheduling for LLM Serving with Layered Prefill | MLSys' 26
- [HELIOS](https://arxiv.org/abs/2504.10724): Adaptive Model And Early-Exit Selection for Efficient LLM Inference Serving | MLSys' 26
- [BatchLLM](https://arxiv.org/abs/2412.03594): Optimizing Large Batched LLM Inference with Global Prefix Sharing and Throughput-oriented Token Batching | MLSys' 26
- [GhostServe](https://arxiv.org/abs/2605.00831): A Lightweight Checkpointing System in the Shadow for Fault-Tolerant LLM Serving | MLSys' 26
- [PRISM](https://arxiv.org/abs/2602.01762): Parametrically Refactoring Inference for Speculative Decoding Draft Models | MLSys' 26
- [FarSkip-Collective](https://arxiv.org/abs/2511.11505): Unhobbling Blocking Communication in Mixture of Experts Models | MLSys' 26
- [Efficient Data Passing for Serverless Inference Workflows: A GPU-Centric Approach](https://dl.acm.org/doi/10.1145/3767295.3769336) | EuroSys' 26
- [TrustWeave: Integrity Measurement and Attestation for Multi-Cloud LLMs](https://dl.acm.org/doi/10.1145/3767295.3803586) | EuroSys' 26
- [Stream2LLM: Overlapping Context Streaming and Prefill for Low-Latency LLM Serving](https://mlsys.org/virtual/2026/oral/3842) | MLSys' 26
- [Locality-Aware Beam Scheduling for Efficient Test-Time Compute](https://mlsys.org/virtual/2026/oral/3788) | MLSys' 26
- [Optimizing Deployment Configurations for LLM Inference](https://mlsys.org/virtual/2026/oral/3780) | MLSys' 26
- [ContextPilot: Fast Long-Context Inference via Context Reuse](https://mlsys.org/virtual/2026/oral/3810) | MLSys' 26
- [Speculative Decoding: Performance or Illusion?](https://mlsys.org/virtual/2026/oral/3782) | MLSys' 26
- [SHIP: SRAM-Based Huge Inference Pipelines for Fast LLM Serving](https://mlsys.org/virtual/2026/oral/3834) | MLSys' 26
- [BEAM: Joint Resource-Power Optimization for LLM Inference](https://mlsys.org/virtual/2026/oral/3849) | MLSys' 26
- [Beyond the Buzz: A Pragmatic Take on Inference Disaggregation](https://mlsys.org/virtual/2026/oral/3819) | MLSys' 26
- [PLA-Serve: Prefill-Length-Aware LLM Serving System](https://mlsys.org/virtual/2026/oral/3787) | MLSys' 26
- [Accelerating Reasoning Model Inference with Sparse Self-Speculative Decoding](https://mlsys.org/virtual/2026/oral/3733) | MLSys' 26
- [FaaScale: Unlocking Fast LLM Scaling for Serverless Inference](https://mlsys.org/virtual/2026/oral/3769) | MLSys' 26
- [Breaking the Ice: Analyzing Cold Start Latency in vLLM](https://mlsys.org/virtual/2026/oral/3784) | MLSys' 26
- [Demystifying the Mixture of Experts Serving Tax](https://mlsys.org/virtual/2026/oral/3764) | MLSys' 26
- [RaidServe: High-Performance Resilient LLM Serving](https://mlsys.org/virtual/2026/oral/3856) | MLSys' 26
- [Toward Principled LLM Safety Testing: Solving the Jailbreak Oracle Problem](https://mlsys.org/virtual/2026/oral/3739) | MLSys' 26
- [ZeRO-Prefill](https://arxiv.org/abs/2605.02960): Zero Redundancy Overheads in MoE Prefill Serving | NSDI' 27
- [SkyNomad](https://arxiv.org/abs/2601.06520): On Using Multi-Region Spot Instances to Minimize AI Batch Job Cost | UCB
- [Qrita](https://arxiv.org/abs/2602.01518): High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection | UCB
- [The Time is Here for Just-in-Time Systems](https://arxiv.org/abs/2605.24096): Challenges and Opportunities for Adaptive AI/ML Serving | UCB
- [Event Tensor](https://arxiv.org/abs/2604.13327): A Unified Abstraction for Compiling Dynamic Megakernels for Low-Latency Serving | MLSys' 26
- [XGrammar-2](https://arxiv.org/abs/2601.04426): Efficient Dynamic Structured Generation Engine for Agentic LLMs | CMU
- [Prism (Superoptimizer)](https://arxiv.org/abs/2604.15272): Symbolic Superoptimization of Tensor Programs | CMU
- [Coral](https://arxiv.org/abs/2605.04357): Cost-Efficient Multi-LLM Serving over Heterogeneous Cloud GPUs | CMU
- [LAPS](https://arxiv.org/abs/2601.11589): A Length-Aware-Prefill LLM Serving System | CMU/MBZUAI
- [Where Do the Joules Go?](https://arxiv.org/abs/2601.22076): Diagnosing Inference Energy Consumption | UMich
- [SYMPHONY](https://www.usenix.org/conference/nsdi26/presentation/agarwal): Enabling Compute-Memory Disaggregation in LLM Serving Systems | NSDI' 26
- [OpenTela](https://www.usenix.org/conference/osdi26/presentation/yao): Unifying Decentralized Computing Resources for Heterogeneous LLM Serving | OSDI' 26
- [Speculative Speculative Decoding](https://arxiv.org/abs/2603.03251): Parallelizing the Speculate-then-Verify Dependency | ICLR' 26
- [WWW.Serve](https://arxiv.org/abs/2603.20661): Interconnecting Global LLM Services through Decentralization | CMU
- [Not All Prefills Are Equal](https://arxiv.org/abs/2603.13358): PPD Disaggregation for Multi-turn LLM Serving | UChicago
- [Hexcute](https://arxiv.org/abs/2504.16214): A Compiler Framework for Automating Layout Synthesis in GPU Programs | CGO' 26
- [AutoScout](https://arxiv.org/abs/2603.11603): Structured Optimization for Automating ML System Configuration | UT Austin
- [VoltanaLLM](https://arxiv.org/abs/2509.04827): Energy-Efficient and SLO-Aware Disaggregated LLM Serving | ISC' 26
- [Regulating Branch Parallelism in LLM Serving](https://arxiv.org/abs/2605.06914): Balancing Intra-Request Branch Admission against Co-batched Latency | Stanford
- [Strata](https://arxiv.org/abs/2508.18572): Hierarchical Context Caching for Long-Context LLM Serving | OSDI' 26
- [ECHO](https://www.usenix.org/conference/osdi26/presentation/liu-guangda): Efficient KV Cache Offloading with Lossless Prefetching for Serving Native Sparse Attention LLMs | OSDI' 26
- [No Buffer, No Bottleneck](https://www.usenix.org/conference/osdi26/presentation/luo): Efficient Zero-Copy KV Cache Offloading for Long-Context LLMs | OSDI' 26
- [Simple Is Better](https://www.usenix.org/conference/osdi26/presentation/zhang-dingyan): Multiplication May Be All You Need for LLM Request Scheduling | OSDI' 26
- [BatchGen](https://www.usenix.org/conference/osdi26/presentation/xu-tairan): An Architecture for Scalable and Efficient Batch Inference | OSDI' 26
- [Efficient LLM Serving on Commodity GPU Clusters](https://www.usenix.org/conference/osdi26/presentation/du): Data-Reduced Cross-Instance Orchestration for LLM Serving | OSDI' 26
- [Revisiting Pipeline Parallelism for LLM Serving](https://www.usenix.org/conference/osdi26/presentation/hwang): Revisiting pipeline parallelism as an alternative to tensor parallelism for online LLM serving | OSDI' 26
- [Kairox](https://www.usenix.org/conference/osdi26/presentation/jiang-yapeng): Adaptive GPU-CPU Hybrid LLM Inference via Online Neuron Balancing | OSDI' 26
- [StriaTrace](https://www.usenix.org/conference/osdi26/presentation/wu-haonan): Efficient Tracing and Diagnosis for Online LLM Inference | OSDI' 26
- [MOSAIC](https://arxiv.org/abs/2610.25431): Multi-Objective Search for Allocating Inference Cache Across LLM Decoder Layers — learns per-layer KV-cache budgets for token-eviction methods via multi-objective NAS
- [LoopDuet](https://arxiv.org/abs/2611.07211): Not All Loops Cost the Same: Phase-Dependent Depth for Serving Looped Transformers | [Code](https://github.com/ZhixuDu/LoopDuet) | Duke
- [The FastPath Agentic Recipe: 50% More Agents and 60% More Throughput at Equal P90 Interactivity on Stock SGLang](https://doi.org/10.5281/zenodo.24457433): Measurement of six existing SGLang flags (FP8 KV cache and HiCache) on the published InferenceX H200 agent cell | Zenodo 2026, FastPathLabs
- [The FastPath KV-Cost Router](https://doi.org/10.5281/zenodo.24712130): Measurement of request routing by estimated time to first token, with a gateway hold, against llm-d, the vLLM router, the SGLang router and NVIDIA Dynamo on stock vLLM | Zenodo 2026, FastPathLabs

#### Agent Systems

<details>
<summary><b>2024</b></summary>

- [ALTO](https://arxiv.org/abs/2403.04311): An Efficient Network Orchestrator for Compound AI Systems | Stanford & UCB
- [Parrot](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan): Efficient Serving of LLM-based Applications with Semantic Variable | OSDI' 24
- [Efficiently Serving LLM Reasoning Programs with Certaindex](https://arxiv.org/pdf/2412.20993) | UCSD
- [DroidSpeak](https://arxiv.org/abs/2411.02820): KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving
- [ServeGen](https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen): Workload Characterization and Generation of Large Language Model Serving in Production | NSDI' 26
- [Libra](https://www.usenix.org/conference/nsdi26/presentation/ruan-libra): Flexible Request Partitioning and Scheduling for Serving Unbalanced and Dynamic LLM Workloads | NSDI' 26
- [HydraServe](https://www.usenix.org/conference/nsdi26/presentation/lou): Minimizing Cold Start Latency for Serverless LLM Serving in Public Clouds | NSDI' 26
- [SwiftEP](https://www.usenix.org/conference/nsdi26/presentation/li-xingyi): Accelerating MoE Inference with Buffer Fusion and TMA Offloading | NSDI' 26
- [PlanetServe](https://www.usenix.org/conference/nsdi26/presentation/fang): A Decentralized, Scalable, and Privacy-Preserving Overlay for Democratizing Large Language Model Serving | NSDI' 26
- [ZipLLM](https://www.usenix.org/conference/nsdi26/presentation/wang-zirui): Efficient LLM Storage via Model-Aware Synergistic Data Deduplication and Compression | NSDI' 26
- [Taming Inference Workloads at Global Scale](https://doi.org/10.1145/3830418.3843855): Foundation Model Serving in Amazon Bedrock | AWS | SOSP' 26
- [Janus](https://doi.org/10.1145/3830418.3843867): Multi-LLM Serving at Production Scale | PKU/JD | SOSP' 26
- [ACDC](https://doi.org/10.1145/3830418.3843877): Characterizing and Optimizing Offline LLM Inference in Production | Alibaba | SOSP' 26
- [LLM-42](https://doi.org/10.1145/3830418.3843901): Enabling Determinism in LLM Inference with Verified Speculation | Microsoft | SOSP' 26
- [LMTracer](https://doi.org/10.1145/3830418.3843871): Fine-Grained and Real-Time Performance Profiling for Production LLM Systems | SOSP' 26
- [StreamEP](https://doi.org/10.1145/3830418.3843869): Straggler-Tolerant MoE Decoding without Communication Barriers | SOSP' 26
- [MeshRT](https://doi.org/10.1145/3830418.3843856): Compile-Time Governed Wafer-Scale Runtime for Low-Latency High-Throughput Inference | SOSP' 26
- [Wavel](https://doi.org/10.1145/3830418.3843884): A Fast and Efficient Compilation System for Wafer-Scale Accelerators | SOSP' 26
- [Sandhi](https://doi.org/10.1145/3830418.3843911): Fine-Grained Merging for Memory Efficient Multi-Model Serving | SOSP' 26
- [Beyond Utilization](https://doi.org/10.1145/3830418.3843913): Energy-Conscious GPU Sharing for Inference Serving | SOSP' 26
- [TensorDex](https://doi.org/10.1145/3830418.3843872): A Compact, Tensor-Centric Storage System for Modern AI Models | SOSP' 26
- [ELDR](https://arxiv.org/abs/2607.00466): Expert-Locality-Aware Decode Routing for PD-Disaggregated MoE Serving | Microsoft | ATC' 26
- [ARK](https://arxiv.org/abs/2610.41160): Avoiding Routing Collisions for KV Cache Transfer in Disaggregated LLM Inference | SIGCOMM' 26
- [Ekka](https://arxiv.org/abs/2606.04594): Automated Diagnosis of Silent Errors in LLM Inference | UW | ICML' 26
- [TokenRouter](https://arxiv.org/abs/2610.12242): Efficient Serving System for Token-Level LLM Routing | Tsinghua | NeurIPS' 26
- [JetSpec](https://arxiv.org/abs/2606.18394): Breaking the Scaling Ceiling of Speculative Decoding with Parallel Tree Drafting
- [The Serialized Bridge](https://arxiv.org/abs/2606.23969): Understanding and Recovering LLM Serving Performance under Blackwell GPU Confidential Computing
- [Moebius](https://arxiv.org/abs/2606.26607): Serving Mixture-of-Expert Models with Seamless Runtime Parallelism Switch
- [Lynx](https://arxiv.org/abs/2607.01831): Progressive Speculative Quantization for accelerating KV Transfer in Long-Context Inference
- [Full-Pipeline Inference Optimization for MiMo-V2.5 Series](https://arxiv.org/abs/2607.13095): Pushing Hybrid SWA Efficiency to the Limit | Xiaomi
- [ExpertPlex](https://arxiv.org/abs/2607.18002): A High-Goodput Disaggregated Serving System for MoE LLMs with Adaptive Persistent Kernels
- [AngelSpec](https://arxiv.org/abs/2607.25852): Unified training framework for MTP and block-parallel speculators towards real-world high-performance inference
- [FlashBoot](https://arxiv.org/abs/2608.08482): Sub-Second Weight Loading for Large Models at Rack Scale
- [A Year in LLM Serving](https://arxiv.org/abs/2608.13573): Workload Evolution, Caching and Load-Balancing from a one-year public production trace | Harvard
- [CoRun](https://arxiv.org/abs/2608.14376): Padding is Simple and Efficient for Deterministic LLM Inference
- [Fast Recovery for LLM Serving via Decoupled Device Memory Lifetime in Dynamo](https://arxiv.org/abs/2609.25451): Fast engine restart by decoupling GPU memory lifetime from the serving process
- [When Fancy Eviction Fails](https://arxiv.org/abs/2609.28870): Rethinking Cache Replacement For LLM Prefix Reuse
- [Vosti](https://arxiv.org/abs/2609.38981): Specifying, Implementing, and Verifying Deterministic LLM Inference
- [Detent](https://arxiv.org/abs/2611.10611): Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed
- [PD Next](https://arxiv.org/abs/2612.26609): Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving
- [FlashAccel](https://arxiv.org/abs/2607.10186): Leveraging High-Bandwidth Flash (HBF) for High-Throughput LLM Inference
- [HBF Sucks?](https://arxiv.org/abs/2608.11668): A Full-Stack Characterization of High-Bandwidth Flash for KV-Centric LLM Serving
- [Trillion-Parameter MoE in a Box](https://arxiv.org/abs/2609.15636): Decoupling Memory Provisioning with High-Bandwidth Flash
- [RecoGEM](https://arxiv.org/abs/2611.12296): A Serving System for Production-Scale Generative Recommendation
- [SkyVoyager](https://www.usenix.org/conference/nsdi27/presentation/li-zhifei): Using Multi-Region Spot Instances to Minimize AI Batch Job Cost | NSDI' 27

</details>

<details>
<summary><b>2025</b></summary>

- [Supporting Our AI Overlords](https://arxiv.org/pdf/2509.00997): Redesigning Data Systems to be Agent-First | UCB
- [Agentix (formerly Autellix)](https://arxiv.org/abs/2502.13965): An Efficient Serving Engine for LLM Agents as General Programs | UCB | NSDI' 26
- [RAGO](https://arxiv.org/abs/2503.14649v2): Systematic Performance Optimization for Retrieval-Augmented Generation Serving | ISCA'25
- [Circinus](https://arxiv.org/abs/2504.16397): Efficient Query Planner for Compound ML Serving | UIUC
- [Patchwork: A Unified Framework for RAG Serving](https://arxiv.org/abs/2505.07833)
- [DS SERVE](https://berkeley-large-rag.github.io/RAG-DS-Serve/): A Framework for Efficient and Scalable Neural Retrieval | UCB
- [KVFlow](https://arxiv.org/abs/2507.07400): Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows
- [Murakkab](https://arxiv.org/abs/2508.18298): Resource-Efficient Agentic Workflow Orchestration in Cloud Platforms | OSDI' 26
- [HedraRAG: Co-Optimizing Generation and Retrieval for Heterogeneous RAG Workflows](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [METIS: Fast Quality-Aware RAG Systems with Configuration Adaptation](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Aragog: Just-in-Time Model Routing for Scalable Serving of Agentic Workflows](https://arxiv.org/pdf/2511.20975)

</details>

**2026**
- [DualPath](https://arxiv.org/abs/2602.21548): Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference | DeepSeek
- [AIMS](https://dl.acm.org/doi/10.1145/3767295.3803622): Cost-Efficient LLM-Based Agent Deployment in Hybrid Cloud-Edge Environments | EuroSys' 26
- [From Imperative to Declarative](https://dl.acm.org/doi/10.1145/3767295.3803576): Towards LLM-friendly OS Interfaces for Boosted Computer-Use Agents | EuroSys' 26
- [Hippocampus](https://arxiv.org/abs/2602.13594): An Efficient and Scalable Memory Module for Agentic AI | MLSys' 26
- [PROMPTS: Performance Optimization via Multi-Agent Planning for Test-time Compute Scaling](https://mlsys.org/virtual/2026/oral/3843) | MLSys' 26
- [TeleRAG: Efficient Retrieval-Augmented Generation Inference with Lookahead Retrieval](https://mlsys.org/virtual/2026/poster/3573) | MLSys' 26
- [OpenHands Software Agent SDK](https://mlsys.org/virtual/2026/poster/3526) | MLSys' 26
- [FlashAgents: Accelerating Multi-Agent LLM Systems via Streaming Prefill Overlap](https://mlsys.org/virtual/2026/poster/3537) | MLSys' 26
- [AgenticCache: Cache-Driven Asynchronous Planning for Agentic LLM Systems](https://mlsys.org/virtual/2026/oral/3806) | MLSys' 26
- [Matrix: Peer-to-Peer Multi-Agent Synthetic Data Generation](https://mlsys.org/virtual/2026/oral/3753) | MLSys' 26
- [Ontology-Guided Long-Term Agent Memory for Conversational RAG](https://mlsys.org/virtual/2026/oral/3738) | MLSys' 26
- [OSWorld-Human: Benchmarking Efficiency of Computer-Use Agents](https://mlsys.org/virtual/2026/oral/3865) | MLSys' 26
- [KAIROS](https://arxiv.org/abs/2604.16682): Stateful, Context-Aware, Power-Efficient Agentic Inference Serving | UMich
- [ThunderAgent](https://arxiv.org/abs/2602.13692): A Simple, Fast and Program-Aware Agentic Inference System | CMU
- [Vortex](https://arxiv.org/abs/2606.06453): Efficient and Programmable Sparse Attention Serving for AI Agents | CMU
- [Nalar](https://arxiv.org/abs/2601.05109): An Agent Serving Framework Separating Workflow Specification from Execution | UT Austin
- [Concurrency without Model Changes](https://arxiv.org/abs/2605.15077): Future-based Asynchronous Function Calling for LLMs | UCB
- [Agent JIT Compilation](https://arxiv.org/abs/2605.21470): Latency-Optimizing Web Agent Planning and Scheduling | ICML' 26
- [SemWeave](https://dl.acm.org/doi/10.1145/3788853.3801593): Semantic Common Expressions for LLM-powered Query Processing | SIGMOD' 26
- [Breaking the Reward Barrier](https://www.usenix.org/conference/osdi26/presentation/zhong): Accelerating Tree-of-Thought Reasoning via Speculative Exploration | OSDI' 26
- [Disentangling Graph Dependencies for Efficient Billion-Scale GPU Vector Search](https://www.usenix.org/conference/osdi26/presentation/zhao) | OSDI' 26
- [Helmsman](https://www.usenix.org/conference/osdi26/presentation/huang-yuchen): The Clustering Strikes Back — Building Cost-Effective and High-Performance ANNS at Scale | OSDI' 26

#### Serving at the edge

<details>
<summary><b>Before 2024</b></summary>

- [STI](https://arxiv.org/abs/2207.05022): Turbocharge NLP Inference at the Edge via Elastic Pipelining | ASPLOS 23
- [LLM in a flash: Efficient Large Language Model Inference with Limited Memory](https://arxiv.org/abs/2312.11514) | Apple
- [Cortex](https://www.usenix.org/conference/nsdi26/presentation/ruan-cortex): Achieving Low-Latency, Cost-Efficient Remote Data Access For LLM via Semantic-Aware Knowledge Caching | NSDI' 26
- [Don't Let AI Agents YOLO Your Files](https://doi.org/10.1145/3830418.3843858): Information and Control in Agent-Native Filesystems | SOSP' 26
- [AgileLog](https://doi.org/10.1145/3830418.3843875): A Forkable Shared Log for Agents on Data Streams | SOSP' 26
- [Skill VM](https://doi.org/10.1145/3830418.3843874): Write Once, Run Everywhere Efficiently | SOSP' 26
- [DeltaBox](https://arxiv.org/abs/2605.22781): Millisecond-Scale Sandbox Checkpoint and Rollback for Stateful AI Agents | ATC' 26
- [GraphFlow](https://arxiv.org/abs/2605.22566): A Graph-Based Workflow Management for Efficient LLM-Agent Serving | ICML' 26
- [DeepSeek Elastic Compute (DSec)](https://arxiv.org/abs/2609.22978): A Sandbox Infrastructure for Effective Agentic Training at Scale | DeepSeek
- [Sandman](https://arxiv.org/abs/2610.39711): A Sandbox Service for Production Agentic Reinforcement Learning | Amazon
- [TClone](https://arxiv.org/abs/2605.17320): Low-Latency Forking of Live GUI Environments for Computer-Use Agents
- [TraceLab](https://arxiv.org/abs/2606.30560): Characterizing Coding Agent Workloads for LLM Serving | UW
- [CacheWise](https://arxiv.org/abs/2606.16824): Understanding Workloads and Optimizing KVCache Management for Efficiently Serving LLM Coding Agents
- [AgentSysBench](https://arxiv.org/abs/2608.15127): Characterization of Agentic Workloads and Implications for Serving Systems
- [Understanding Agent Serving at Production Scale](https://arxiv.org/abs/2609.34432): Semantics, workflows, and infrastructure in a two-week trace of 11.7M requests
- [Understanding KV Residency in Production-Scale Agentic LLM Workloads](https://arxiv.org/abs/2610.22863): Four Microsoft M365 workload traces spanning 121M+ model calls
- [A Large-Scale Characterization of Human-Driven Agentic Workloads](https://arxiv.org/abs/2612.11778): 3.7 months of production traffic across 13 agent harnesses
- [MORI](https://arxiv.org/abs/2606.00866): Exploiting Tool-Call Idle Windows for Offloading in Agentic Systems
- [Leyline](https://arxiv.org/abs/2606.01065): KV Cache Directives for Agentic Inference
- [SmoothAgent](https://arxiv.org/abs/2607.00151): Efficient Long-Horizon LLM-Based Agent Serving with Lookahead Context Engineering
- [SPORK](https://arxiv.org/abs/2607.03333): Self-Speculative Forking to Accelerate Agentic LLM Inference
- [SMetric](https://arxiv.org/abs/2607.08565): Rethink LLM Scheduling for Serving Agents with Balanced Session-centric Scheduling
- [SpecBox](https://arxiv.org/abs/2607.23933): Speculative Sandbox Scheduling for Efficient LLM Agent Serving
- [TomasuLLM](https://arxiv.org/abs/2609.38201): Out-of-Order Speculative Execution for LLM Agents
- [When Cache Pressure Becomes a Trap](https://arxiv.org/abs/2611.02543): Metastability in Agent Serving
- [Evolving Infra](https://arxiv.org/abs/2611.12304): Agent-Adaptive LLM Serving at Scale | MIT
- [AgentZip](https://arxiv.org/abs/2609.11294): Memory Compression for High-Fanout Agent Sandboxes
- [StateFork](https://arxiv.org/abs/2609.38648): Branchable Infrastructure for Agent Exploration
- [Firepool](https://arxiv.org/abs/2611.10832): Brokering Warm GPU Capacity for Agentic and RL Workloads at LinkedIn | LinkedIn
- [Agent libOS](https://arxiv.org/abs/2606.03895): A Runtime Substrate for Capability-Controlled Self-Evolving LLM Agents | Tsinghua
- [CoAgent](https://arxiv.org/abs/2606.15376): Concurrency Control for Multi-Agent Systems
- [Cordon](https://arxiv.org/abs/2606.17573): Semantic Transactions for Tool-Using LLM Agents
- [ActPlane](https://arxiv.org/abs/2606.25189): Programmable OS-Level Policy Enforcement for Agent Harnesses

</details>

<details>
<summary><b>2024</b></summary>

- [PowerInfer](https://arxiv.org/abs/2312.12456): Fast Large Language Model Serving with a Consumer-grade GPU | SOSP' 24
- [MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs](https://arxiv.org/abs/2411.11217)

</details>

<details>
<summary><b>2025</b></summary>

- [InfiniteHiP](https://arxiv.org/abs/2502.08910): Extending Language Model Context Up to 3 Million Tokens on a Single GPU
- [prima.cpp](https://arxiv.org/pdf/2504.08791): PRIMA.CPP: Speeding Up 70B-Scale LLM Inference on Low-Resource Everyday Home Clusters
- [Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25

</details>

**2026**
- [TZ-LLM](https://dl.acm.org/doi/10.1145/3767295.3769334): Protecting On-Device Large Language Models with Arm TrustZone | EuroSys' 26
- [TailorLLM](https://dl.acm.org/doi/10.1145/3767295.3769346): Collaborative End-Cloud Inference of Large and Small Language Models Based on Low-Rank Adaptation | EuroSys' 26
- [Federated Fine-Tuning of Sparsely-Activated Large Language Models on Resource-Constrained Devices](https://dl.acm.org/doi/10.1145/3767295.3769329) | EuroSys' 26
- [Scaling LLM Test-Time Compute with Mobile NPU on Smartphones](https://dl.acm.org/doi/10.1145/3767295.3769382) | EuroSys' 26
- [On-device Semantic Selection Made Low Latency and Memory Efficient with Monolithic Forwarding](https://dl.acm.org/doi/10.1145/3767295.3803572) | EuroSys' 26
- [SwiftFL: Enabling Speculative Training for On-Device Federated Deep Learning](https://dl.acm.org/doi/10.1145/3767295.3803605) | EuroSys' 26
- [viNPU: Optimizing Vision Transformer Inference on Mobile NPUs](https://dl.acm.org/doi/10.1145/3767295.3803619) | EuroSys' 26
- [Efficient, VRAM-Constrained Cross-Lingual Model Inference on Client Devices](https://mlsys.org/virtual/2026/oral/3802) | MLSys' 26
- [Rethinking DVFS for Mobile LLMs: CORE for Energy-Efficient On-Device Inference](https://mlsys.org/virtual/2026/oral/3814) | MLSys' 26
- [IntAttention: Fully Integer Attention Pipeline for Edge LLM Inference](https://mlsys.org/virtual/2026/oral/3848) | MLSys' 26
- [OpenJarvis](https://arxiv.org/abs/2605.17172): Personal AI, On Personal Devices via LLM-Guided Spec Search and Local-Cloud Collaboration | Stanford
- [Sereno](https://www.usenix.org/conference/osdi26/presentation/xin): Taming Memory Bandwidth Contention in Mobile LLM Inference | OSDI' 26
- [Achieving Cloud-Grade SLOs for Local Mixture-of-Experts Inference through CPU–GPU Hybrid Design](https://www.usenix.org/conference/osdi26/presentation/wang-wenxin) | OSDI' 26
- [Unleash All Cores](https://www.usenix.org/conference/osdi26/presentation/sang): Asymmetry-Aware Scalable DNN Inference on Mobile CPUs | OSDI' 26
- [Unlocking the Edge deployment and ondevice acceleration of multi-LoRA enabled one-for-all foundational LLM](https://arxiv.org/abs/2604.18655): LoRAs as runtime inputs to a single frozen graph, concurrent multi-stream decoding and draft-free self-speculative decoding on mobile NPUs | ACL Findings' 26
- [EC2-Bench](https://arxiv.org/abs/2610.17816): Empowering Edge Agents: A Systematic Analysis of Edge-Cloud Collaboration in LLM Agent Execution | [Code](https://github.com/OpenBMB/EC2-Bench) | Tsinghua & Northeastern Univ. (China)


#### System Efficiency Optimization - Model Co-design

<details>
<summary><b>Before 2024</b></summary>

- [FastServe: Fast Distributed Inference Serving for Large Language Models](https://arxiv.org/abs/2305.05920) | PKU | NSDI' 26
- [FrugalGPT](https://arxiv.org/pdf/2305.05176.pdf): How to Use Large Language Models While Reducing Cost and Improving Performance |  Stanford
- [H2O](https://arxiv.org/abs/2306.14048): Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models | ICML ES-FoMo Workshop 2023
- [Inference with Reference](https://arxiv.org/abs/2304.04487): Lossless Acceleration of Large Language Models
- [SkipDecode](https://arxiv.org/abs/2307.02628): Autoregressive Skip Decoding with Batching and Caching for Efficient LLM Inferencex
- [Scissorhands](https://arxiv.org/abs/2305.17118): Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time
- [Knowledge-preserving Pruning for Pre-trained Language Models without Retraining](https://arxiv.org/pdf/2308.03449.pdf) | SNU
- [Accelerating LLM Inference with Staged Speculative Decoding](https://arxiv.org/pdf/2308.04623.pdf) | ICML' 23
- [SpecInfer](https://www.cs.cmu.edu/~zhihaoj2/papers/specinfer.pdf): Accelerating Generative LLM Serving with Speculative Inference and Token Tree Verification | CMU
- [Deja Vu](https://proceedings.mlr.press/v202/liu23am.html): Contextual Sparsity for Efficient LLMs at Inference Time | ICML' 23
- [S3](https://arxiv.org/pdf/2306.06000.pdf): Increasing GPU Utilization during Generative Inference for Higher Throughput | Havard
- [LLMCad](https://arxiv.org/abs/2309.04255): Fast and Scalable On-device Large Language Model Inference
- [Skeleton-of-Thought](https://arxiv.org/abs/2307.15337): Large Language Models Can Do Parallel Decoding | THU
- [LoRAShear](https://arxiv.org/abs/2310.18356): Efficient Large Language Model Structured Pruning and Knowledge Recovery ｜ Microsoft
- [Ring Attention](https://arxiv.org/pdf/2310.01889.pdf) with Blockwise Transformers for Near-Infinite Context | UCB
- [Training Transformers with 4-bit Integers](https://arxiv.org/abs/2306.11987) | NeurIPS' 23
- [BaseRT](https://arxiv.org/abs/2607.00501): LLM Inference on Apple Silicon via Native Metal
- [FreeToken](https://arxiv.org/abs/2608.16157): Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution
- [SSD-LLaMA](https://arxiv.org/abs/2609.18110): SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC
- [Ostinato](https://arxiv.org/abs/2611.11533): Low-Latency CPU-GPU MoE Inference for Local Agents
- [ESPA](https://arxiv.org/abs/2612.29160): An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices | PKU

</details>

<details>
<summary><b>2024</b></summary>

- [Learned Best-Effort LLM Serving](https://arxiv.org/abs/2401.07886) | UCB
- [Star Attention](https://arxiv.org/pdf/2411.17116) : Efficient LLM Inference over Long Sequences| NVIDIA
- [Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization](https://arxiv.org/abs/2403.12422) | ICML' 24

</details>

<details>
<summary><b>2025</b></summary>

- [Sparse-Linear Attention](https://www.arxiv.org/pdf/2509.24006): SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse–Linear Attention | Tsinghua
- [FFN Fusion](https://arxiv.org/abs/2503.18908): Rethinking Sequential Computation in Large Language Models
- [SpargeAttention](https://arxiv.org/pdf/2502.18137): SpargeAttention: Accurate and Training-free Sparse Attention Accelerating Any Model Inference | ICML' 25
- [COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training](https://arxiv.org/abs/2410.19313) | ICLR'25
- [Efficient Mixed-Precision Large Language Model Inference with TurboMind](https://arxiv.org/pdf/2508.15601v1) | Shanghai AI Lab

</details>

**2026**
- [Reducing GPU Memory Fragmentation via Spatio-Temporal Allocation Planning](https://arxiv.org/abs/2507.16274) | EuroSys' 26
- [SAS](https://dl.acm.org/doi/10.1145/3767295.3769364): Sparse Attention Synthesizer for Efficient Language Model Inference | EuroSys' 26
- [LLMFolder](https://dl.acm.org/doi/10.1145/3767295.3769339): Revisiting Constant Folding in Large Language Models | EuroSys' 26
- [FlashAttention-4](https://arxiv.org/abs/2603.05451): Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (Blackwell) | MLSys' 26
- [BLASST: Dynamic Blocked Attention Sparsity for Scalable Transformer Inference](https://mlsys.org/virtual/2026/poster/3631) | MLSys' 26
- [Attribution-based Sparse Activation in Large Language Models](https://mlsys.org/virtual/2026/poster/3556) | MLSys' 26
- [MixLLM: LLM Quantization with Global Mixed-Precision between Output and Embeddings](https://mlsys.org/virtual/2026/oral/3805) | MLSys' 26
- [MAC-Attention: Match-Amend-Complete Attention for Efficient Long-Context Inference](https://mlsys.org/virtual/2026/oral/3794) | MLSys' 26
- [Flashlight: PyTorch Compiler Extensions for Attention Variants](https://mlsys.org/virtual/2026/poster/3540) | MLSys' 26
- [CAGE: Curvature-Aware Gradient Estimation for Quantization-Aware Training](https://mlsys.org/virtual/2026/oral/3841) | MLSys' 26
- [OPKV: Recallable Sparsity in Paged KV Cache for Efficient LLM Inference](https://mlsys.org/virtual/2026/poster/3621) | MLSys' 26
- [Using Span Queries to Optimize Cache and Attention Locality](https://mlsys.org/virtual/2026/oral/3747) | MLSys' 26
- [SLA2](https://arxiv.org/abs/2602.12675): Sparse-Linear Attention with Learnable Routing and QAT | UCB
- [SageBwd](https://arxiv.org/abs/2603.02170): A Trainable Low-bit Attention for Efficient Training | UCB
- [Inference Time Context Sparsity](https://arxiv.org/abs/2605.24168): Illusion or Opportunity? | UCB
- [Tilus](https://arxiv.org/abs/2504.12984): A Tile-Level GPGPU Programming Language for Low-Precision Computation | ASPLOS' 26
- [PuzzleMoE](https://arxiv.org/abs/2511.04805): Efficient Compression of Large MoE Models via Sparse Expert Merging and Bit-packed Inference | ICML' 26
- [Sieve](https://arxiv.org/abs/2605.11277): Dynamic Expert-Aware PIM Acceleration for Evolving Mixture-of-Experts Models | Stanford
- [Streaming Tensor Programs](https://arxiv.org/abs/2511.07776): A Streaming Abstraction for Dynamic Parallelism on Dataflow Accelerators | ASPLOS' 26
- [FuseFlow](https://arxiv.org/abs/2511.04768): A Fusion-Centric Compilation Framework for Sparse Deep Learning on Streaming Dataflow | ASPLOS' 26
- [Optimal Software Pipelining and Warp Specialization for Tensor Core GPUs](https://www.usenix.org/conference/osdi26/presentation/soi) | OSDI' 26
- [TileLoom](https://www.usenix.org/conference/osdi26/presentation/li-wei): Automatic Dataflow Planning for Tile-Based Languages on Spatial Dataflow Accelerators | OSDI' 26
- [MPK](https://www.usenix.org/conference/osdi26/presentation/cheng): A Compiler and Runtime for Mega-Kernelizing Tensor Programs into a Single High-Performance Multi-GPU Kernel | OSDI' 26
- [GraCE](https://www.usenix.org/conference/osdi26/presentation/ghosh): Unlocking CUDA Graphs with Compiler Support for ML Workloads | OSDI' 26
- [VTC](https://www.usenix.org/conference/osdi26/presentation/hu-muyan): DNN Compilation with Virtual Tensors for Data Movement Elimination | OSDI' 26
- [ADAngel](https://www.usenix.org/conference/osdi26/presentation/liu-yao): Accelerating Arbitrary-Precision Quantized LLMs with Adaptive Computing Mapping | OSDI' 26
- [UEP](https://www.usenix.org/conference/osdi26/presentation/mao-ziming-uep): Portable Expert-Parallel Communication for MoE Serving | OSDI' 26
- [UCCL-Tran](https://www.usenix.org/conference/osdi26/presentation/zhou-yang): An Extensible Software Transport Layer for GPU Networking | OSDI' 26
- [CoPilotIO](https://www.usenix.org/conference/osdi26/presentation/chen-guanyi): CPU as a Co-Pilot for GPU I/O to Free GPU Compute | OSDI' 26

#### Systems for Emerging Model Architectures

Systems for models that break the "stateless weights + append-only KV cache" assumption: hybrid/linear and sparse attention, looped (recurrent-depth) transformers, diffusion LLMs, conditional memory, and test-time training.

**Hybrid / Linear Attention**
- [Twig](https://arxiv.org/abs/2608.01651): Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs | HPCA' 27
- [AVMP](https://arxiv.org/abs/2605.22416): Asymmetric Virtual Memory Paging for Hybrid Mamba-Transformer Inference
- [HYPIC](https://arxiv.org/abs/2607.01299): Position-Independent Caching for Hybrid-Attention LLM Serving
- [DeltaLog](https://arxiv.org/abs/2608.15533): Deferred Materialization of Recurrent States for Linear Attention Decoding
- [Tail-Replay](https://arxiv.org/abs/2608.30310): Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs
- [SuffixReplay](https://arxiv.org/abs/2609.33477): Prefix Caching via Suffix Replay for Hybrid LLMs without recurrent-state checkpoints
- [HiState](https://arxiv.org/abs/2610.41508): Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads
- [Architecture-aware Kimi Delta Attention Inference on AMX CPUs](https://arxiv.org/abs/2612.12960): CPU kernels for KDA prefill and decode

**Sparse Attention**
- [FlashMemory-DeepSeek-V4](https://arxiv.org/abs/2606.09079): Lightning Index Ultra-Long Context via Lookahead Sparse Attention | Tencent
- [SAC](https://arxiv.org/abs/2606.19746): Disaggregated KV Cache System for Sparse Attention LLMs with CXL
- [HiSparse](https://arxiv.org/abs/2608.07009): Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management
- [OasisKV](https://arxiv.org/abs/2608.08097): Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching | Microsoft
- [FlashPrefill V2](https://arxiv.org/abs/2608.19758): Block-Sparse Prefill Attention for Long-Context LLM Serving | Tencent
- [MFlashKV](https://arxiv.org/abs/2612.09588): LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving | MiniMax

**Looped / Recurrent-Depth Transformers**
- [Continuous Depth Batching](https://arxiv.org/abs/2608.09444): Depth-adaptive Inference of Looped Language Models
- [LoopKV](https://arxiv.org/abs/2611.04137): Loop-Aware KV Cache Compression for Serving Looped Transformers
- [What Sets the Serving Speed of Looped Language Models?](https://arxiv.org/abs/2611.05150): Measurements and Optimizations Graded by Exactness
- [MixLoop](https://arxiv.org/abs/2612.15467): Mixed-Depth Serving of Looped Language Models via Model-System Co-Design | Amazon
- [LoopServe](https://arxiv.org/abs/2612.20507): Efficient Serving of Looped Language Models at Loop-Step Granularity

**Diffusion LLMs**
- [Optimus](https://arxiv.org/abs/2605.24832): Elastic Decoding for Efficient Diffusion LLM Serving
- [TeDiServe](https://arxiv.org/abs/2606.29094): High SLO Attainment Serving for Diffusion Language Models
- [Sangam](https://arxiv.org/abs/2607.04206): Efficiently Serving Diffusion LLMs with the AR Stack
- [Serving Masked Diffusion LLMs](https://arxiv.org/abs/2608.23807): Characterization and Design Principles from Real Hardware
- [GroupKV](https://arxiv.org/abs/2609.17573): Hierarchical KV Cache Management for Long-Context Diffusion LLM Inference
- [Sillage](https://arxiv.org/abs/2612.10463): Fast Serving of Block-Diffusion Mixture-of-Experts Language Models
- [ChronoServe](https://arxiv.org/abs/2612.21600): High-Throughput Serving for Block-Diffusion Large Language Models

**Conditional Memory / Test-Time Training**
- [RW-TTT](https://arxiv.org/abs/2605.28053): Batched Serving for Request-Owned Test-Time Training State
- [GateRQ](https://arxiv.org/abs/2610.35985): Per-Lookup Precision for Quantized Conditional Memory (Engram) in LLMs

### Multi-Modal Training Systems
- [DISTMM](https://www.usenix.org/conference/nsdi24/presentation/huang): Accelerating distributed multimodal model training | NSDI' 24
- [Optimus:](https://www.arxiv.org/abs/2408.03505) Accelerating Large-Scale Multi-Modal LLM Training by Bubble Exploitation
- [Addressing Model and Data Heterogeneity in Multimodal Large Language Model Training](https://arxiv.org/pdf/2408.04275v1) | PKU
- [Cornstarch](https://arxiv.org/abs/2503.11367): Distributed Multimodal Training Must Be Multimodality-Aware | UMich
- [PipeWeaver](https://arxiv.org/abs/2504.14145): Addressing Data Dynamicity in Large Multimodal Model Training with Dynamic Interleaved Pipeline | SJTU
- [MegaScale-Omni](https://dl.acm.org/doi/10.1145/3767295.3803587): A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production | EuroSys' 26
- [Entrain](https://arxiv.org/abs/2605.27918): Addressing Variable Heterogeneity in Distributed Multimodal Training | UMich
- [LongLive-2.0](https://arxiv.org/abs/2605.18739): An NVFP4 Parallel Infrastructure for Long Video Generation (training and inference) | NVIDIA
- [PULSE](https://arxiv.org/abs/2606.19163): Training Acceleration for Large Diffusion Models with Automatic Pipeline Parallelism | ICDCS' 26
- [Zellige](https://arxiv.org/abs/2608.01150): Moldable Sequence Placement for Mixed Image-Video DiT Training

### Multi-Modal Serving Systems
- [xDiT](https://arxiv.org/abs/2411.01738): an Inference Engine for Diffusion Transformers (DiTs) with Massive Parallelism
- [MOSEL](https://arxiv.org/pdf/2310.18481.pdf): Inference Serving Using Dynamic Modality Selection
- [Approximate Caching for Efficiently Serving Diffusion Models](https://arxiv.org/abs/2312.04429) | Adobe Research
- [Generative AI Beyond LLMs](https://arxiv.org/pdf/2312.14385): System Implications of Multi-Modal Generation | Meta
- [Characterizing and Efficiently Accelerating Multimodal Generation Model Inference](https://arxiv.org/abs/2410.00215) | Meta
- [DistriFusion:](https://arxiv.org/abs/2402.19481) Distributed Parallel Inference for High-Resolution Diffusion Models |  MIT
- [LongVILA: Scaling Long-Context Visual Language Models for Long Videos](https://arxiv.org/abs/2408.10188) | NVIDIA
- [FlexCache: Flexible Approximate Cache System for Video Diffusion](https://arxiv.org/abs/2501.04012) | University of Waterloo
- [DDiT](https://arxiv.org/abs/2506.13497v1): Dynamic Resource Allocation for Diffusion Transformer Model Serving
- [PATCHEDSERVE](https://arxiv.org/pdf/2501.09253): A Patch Management Framework for SLO-Optimized Hybrid Resolution Diffusion Serving
- [ElasticMM](https://arxiv.org/abs/2507.10069): Efficient Multimodal LLMs Serving with Elastic Multimodal Parallelism
- [TetriServe](https://arxiv.org/abs/2510.01565): Efficient DiT Serving for Heterogeneous Image Generation
- [dInfer](https://arxiv.org/abs/2510.08666): An Efficient Inference Framework for Diffusion Language Models
- [Fast-dLLM v2](https://arxiv.org/abs/2509.26328): Efficient Block-Diffusion LLM
- [Argus](https://arxiv.org/abs/2511.06724): Quality-Aware High-Throughput Text-to-Image Inference Serving System
- [Cornserve](https://arxiv.org/abs/2512.14098): Efficiently Serving Any-to-Any Multimodal Models
- [HydraInfer](https://arxiv.org/abs/2505.12658): Hybrid Disaggregated Scheduling for Multimodal Large Language Model Serving
- [Enabling Disaggregated Multi-Stage MLLM Inference via GPU-Internal Scheduling and Resource Sharing](https://arxiv.org/abs/2512.17574)
- [VoxServe](https://arxiv.org/abs/2602.00269): Streaming-Centric Serving System for Speech Language Models
- [dLLM-Serve](https://arxiv.org/abs/2512.17077): Taming the Memory Footprint Crisis for Efficient Diffusion LLM Serving
- [HADIS](https://arxiv.org/abs/2509.00642): Hybrid Adaptive Diffusion Model Serving for Efficient Text-to-Image Generation
- [Efficient Multimodal Serving via Module Multiplexing](https://dl.acm.org/doi/10.1145/3767295.3769389) | EuroSys' 26
- [FlashPS](https://dl.acm.org/doi/10.1145/3767295.3769379): Efficient Generative Image Editing with Mask-aware Caching and Scheduling | EuroSys' 26
- [StreamDiffusionV2](https://arxiv.org/abs/2511.07399): A Streaming System for Dynamic and Interactive Video Generation | MLSys' 26
- [SpecDiff-2](https://arxiv.org/abs/2511.00606): Scaling Diffusion Drafter Alignment For Faster Speculative Decoding | MLSys' 26
- [Million-Scale Text-to-Video Retrieval with Hyperdimensional Computing](https://dl.acm.org/doi/10.1145/3767295.3803610) | EuroSys' 26
- [TriInfer: Hybrid Encode-Prefill-Decode Disaggregation for Multimodal LLM Inference](https://mlsys.org/virtual/2026/oral/3756) | MLSys' 26
- [CDLM: Consistency Diffusion Language Models for Faster Text Generation Sampling](https://mlsys.org/virtual/2026/oral/3785) | MLSys' 26
- [db-SP: Accelerating Sparse Attention for Visual Generative Models](https://mlsys.org/virtual/2026/poster/3575) | MLSys' 26
- [TiDAR: Think in Diffusion, Talk in Autoregression for Multimodal Generation](https://mlsys.org/virtual/2026/poster/3528) | MLSys' 26
- [SlackServe](https://arxiv.org/abs/2606.15319): Adaptive Resource Management and Quality Control for Streaming Video Generation | Peking University, Purdue
- [Quant VideoGen](https://arxiv.org/abs/2602.02958): Auto-Regressive Long Video Generation via 2-Bit KV-Cache Quantization | UCB
- [MonarchRT](https://arxiv.org/abs/2602.12271): Efficient Attention for Real-Time Video Generation | CMU
- [SwiftFusion](https://arxiv.org/abs/2601.20273): Scalable Sequence Parallelism for Distributed Inference of Diffusion Transformers on GPUs | Univ. of Toronto
- [d3LLM](https://arxiv.org/abs/2601.07568): Ultra-Fast Diffusion LLM using Pseudo-Trajectory Distillation | UCSD
- [VLA-Perf](https://arxiv.org/abs/2602.18397): Demystifying VLA Inference Performance | Stanford
- [DiFlow](https://doi.org/10.1145/3830418.3843880): A System for Micro-Serving Text-to-image Diffusion Workflows | HKUST/Alibaba | SOSP' 26
- [Scalable Context Orchestration for Serving LLMs Over Voice](https://doi.org/10.1145/3830418.3843860): Context-management middleware for voice LLM services | SOSP' 26
- [M*](https://arxiv.org/abs/2606.12688): A Modular, Extensible, Serving System for Multimodal Models
- [GF-DiT](https://arxiv.org/abs/2606.13501): Scheduling Parallelism for Diffusion Transformer Serving
- [TurboServe](https://arxiv.org/abs/2606.19271): Serving Streaming Video Generation Efficiently and Economically | Tsinghua
- [OmniCast](https://arxiv.org/abs/2606.22983): Interaction-Aware Serving for Real-Time Omni-Modal LLMs
- [Sol Video Inference Engine](https://arxiv.org/abs/2606.23743): Agent-Native Full-Stack Acceleration Framework for Efficient Video Generation
- [Metronome](https://arxiv.org/abs/2607.02640): Bound the Cache, Keep the Beat for Real-Time Interaction Model Serving
- [HorizonServe](https://arxiv.org/abs/2608.01785): Coordinating Request Scheduling with GPU Sharing for Omni-Model Serving
- [Runway Characters](https://arxiv.org/abs/2611.05642): Serving a 57B Video Diffusion Transformer for Real-Time Conversation | Runway
- [Enabling Real-Time Full-Duplex Omni-Modal Inference on Smartphones](https://arxiv.org/abs/2612.21977): Fully on-device MiniCPM-o 4.5 inference on Snapdragon 8 Elite
- [BabelFish](https://arxiv.org/abs/2612.30159): Decoupled Transport and Buffering for Full-Duplex Multimodal Serving Over Real WANs
- [Communication-Efficient Distributed Inference for Video Diffusion Models with Latent Parallelism](https://www.usenix.org/conference/nsdi27/presentation/wu-zhiyuan) | NSDI' 27
- [LatentStore](https://www.usenix.org/conference/nsdi27/presentation/wang-zirui): An Efficient Latent-First Storage System for AI-Generated Images | NSDI' 27

### World Model & Embodied AI Systems

**Interactive World Models**
- [Stateful Worlds, Stateless Elasticity](https://arxiv.org/abs/2607.10389): Exact-State Serving for Interactive World Models
- [Reflex](https://arxiv.org/abs/2612.05223): Serving Interactive World Models in Real Time
- [TeleServe](https://arxiv.org/abs/2612.08979): Serving Interactive Action-Conditioned World Models for Fast Visual Responses
- [Characterizing Responsiveness in Interactive World Model Serving](https://arxiv.org/abs/2612.25931): Action-to-frame latency and throughput of four open models on H100
- [CueKernel](https://arxiv.org/abs/2612.30404): Ahead-of-Time Scheduling for Real-Time Action-Conditioned World Models

**Robotics / Vision-Language-Action (VLA)**
- [Linux AGX](https://doi.org/10.1145/3830418.3843893): An Adaptive GPU eXtension to Linux Fair Scheduling for Physical AI and Robotic Systems | SOSP' 26
- [Beyond LLM Serving](https://arxiv.org/abs/2610.05062): Characterizing Vision-Language-Action Workloads for Embodied AI System Design | ASPLOS' 27
- [ROSA](https://arxiv.org/abs/2607.01088): A Robotics Foundation Model Serving System for Robot Factories
- [Embodied.cpp](https://arxiv.org/abs/2607.02501): A Portable Inference Runtime of Embodied AI Models on Heterogeneous Robots
- [JoyNexus](https://arxiv.org/abs/2607.16074): Service-Oriented Multi-Tenant Post-Training for VLA Models
- [Armory](https://arxiv.org/abs/2608.00337): Action Chunk Scheduling for Batched Robot Policy Serving
- [PhyAI](https://arxiv.org/abs/2608.03682): Real-Time Physical AI at the Edge, Scalable Rollouts in the Cloud
- [Robion](https://arxiv.org/abs/2609.12075): Efficient Vision-Language-Action Management and Serving for Robot Factories
- [VLALagBench](https://arxiv.org/abs/2611.03103): Understanding When and Why VLA Inference Latency Matters
- [MotionServe](https://arxiv.org/abs/2611.30083): Efficient Multi-Robot Serving by Exploiting Robot Execution Slack
- [RONDO](https://arxiv.org/abs/2612.00673): Segment-Level Continuous Batching for Multi-Tenant Flow-VLA Serving

## LLM for Systems
- [Large Language Models for Compiler Optimization](https://arxiv.org/abs/2309.07062)
- [The Hitchhiker's Guide to Program Analysis](https://arxiv.org/abs/2308.00245): A Journey with Large Language Models
- [LLM-Assisted Code Cleaning For Training Accurate Code Generators](https://arxiv.org/abs/2311.14904) | UCB
- [Efficient Multi-Task Large Model Training via Data Heterogeneity-aware Model Management](https://arxiv.org/abs/2409.03365)
- [If At First You Don't Succeed, Try, Try, Again...?](https://www.microsoft.com/en-us/research/publication/if-at-first-you-dont-succeed-try-try-again-insights-and-llm-informed-tooling-for-detecting-retry-bugs-in-software-systems/) | SOSP' 24
- [Aceso](https://dl.acm.org/doi/pdf/10.1145/3627703.3629554): Efficient Parallel DNN Training through Iterative Bottleneck Alleviation | EuroSys '24
- [GMorph](https://dl.acm.org/doi/10.1145/3627703.3650074): Accelerating Multi-DNN Inference via Model Fusion | EuroSys '24
- [Automatic Root Cause Analysis via Large Language Models for Cloud Incidents](https://dl.acm.org/doi/10.1145/3627703.3629553) | EuroSys '24
- [KNighter: Transforming Static Analysis with LLM-Synthesized Checkers](https://sigops.org/s/conferences/sosp/2025/accepted.html) | SOSP' 25
- [Barbarians at the Gate: How AI is Upending Systems Research](https://arxiv.org/abs/2510.06189)
- [Let the Barbarians In](https://arxiv.org/abs/2512.14806): How AI Can Accelerate Systems Performance Research
- [AI Research Engineering Skills Library](https://github.com/zechenzhangAGI/claude-ai-research-skills): A collection of AI research engineering skills and best practices
- [K-Search](https://arxiv.org/abs/2602.19128): LLM Kernel Generation via Co-Evolving Intrinsic World Model
- [AI-Driven Research for Databases](https://arxiv.org/abs/2604.06566): Automated database optimization via co-evolving evaluators and AI-generated solutions
- [No More Translation at Runtime](https://dl.acm.org/doi/10.1145/3767295.3803600): LLM-Empowered Static Binary Translation | EuroSys' 26
- [Unified LLM Model for PPA Prediction from Hardware Code](https://mlsys.org/virtual/2026/poster/3538) | MLSys' 26
- [Optimizing PyTorch Inference with LLM-Based Multi-Agent Systems](https://mlsys.org/virtual/2026/oral/3823) | MLSys' 26
- [AccelOpt: Self-Improving LLM Agentic System for Kernel Optimization](https://mlsys.org/virtual/2026/oral/3808) | MLSys' 26
- [VeriMoA: Mixture-of-Agents for Spec-to-HDL Verification and Generation](https://mlsys.org/virtual/2026/poster/3632) | MLSys' 26
- [AVO](https://arxiv.org/abs/2603.24517): Agentic Variation Operators for Autonomous Evolutionary Search of GPU Attention Kernels | CMU/UW
- [FlashInfer-Bench](https://arxiv.org/abs/2601.00227): Building the Virtuous Cycle for AI-driven LLM Systems | UW
- [VibeTensor](https://arxiv.org/abs/2601.16238): System Software for Deep Learning, Fully Generated by AI Agents | UW
- [SOL-ExecBench](https://arxiv.org/abs/2603.19173): Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits | UW
- [FastKernels](https://arxiv.org/abs/2605.23215): Benchmarking GPU Kernel Generation in Production | CMU
- [CUCo](https://arxiv.org/abs/2603.02376): An Agentic Framework for Compute and Communication Co-design | UT Austin
- [Ave (formerly ARGUS)](https://arxiv.org/abs/2604.18616): Guiding Agentic GPU Optimization Using Data-Flow Invariants | Stanford | SOSP' 26
- [ECO](https://www.usenix.org/conference/osdi26/presentation/lin-hannah): An AI-Driven Code Efficiency Optimizer for Warehouse Scale Computers | OSDI' 26
- [SMARTTalk](https://www.usenix.org/conference/osdi26/presentation/akewar): Teaching SMART Logs to Talk to LLMs | OSDI' 26
- [TuxBot](https://doi.org/10.1145/3830418.3843885): Semantic-Aware Online OS Tuning with LLMs | SOSP' 26
- [Vulcan](https://arxiv.org/abs/2512.25065): Instance-specialized, Verifiable Systems Heuristics Through LLM-driven Search | UT Austin | EuroSys' 27
- [SpecGen](https://arxiv.org/abs/2606.17518): Accelerating Agentic Kernel Optimization with Speculative Generation
- [The Correctness Illusion in LLM-Generated GPU Kernels](https://arxiv.org/abs/2606.20128): Fuzzing shows fixed-shape benchmark checks pass buggy kernels
- [MaxKernel](https://arxiv.org/abs/2609.04523): Agentic Kernel Generation for TPUs | Google
- [ATTUNE](https://arxiv.org/abs/2610.17528): Agentic Throughput Tuning for LLM Training | Amazon
- [SpecPilot](https://arxiv.org/abs/2611.02501): Autonomous Algorithm Discovery and Systems Optimization for Speculative Decoding
- [ForgeKernel](https://arxiv.org/abs/2611.04998): Self-Evolving GPU Kernels Catching and Surpassing Experts and Agents
- [μSmith](https://arxiv.org/abs/2612.02898): An Agentic Factory for the Fastest Specialized LLM Serving Engines
- [WeaveLayer](https://arxiv.org/abs/2612.03253): A General-Purpose Inference Framework Designed to Be Built by Coding Agents

- [CacheMind: From Miss Rates to Why -- Natural-Language, Trace-Grounded Reasoning for Cache Replacement](https://arxiv.org/abs/2602.12422): Conversational, retrieval-augmented reasoning over CPU cache traces to explain cache-replacement behavior | ASPLOS' 26
- [CACHEFORGE: LLM-Guided End-to-End Generative Cache Replacement Policy for Performance and Hardware Efficiency](https://arxiv.org/abs/2610.07668): Hardware-aware iterative generation and evaluation of C++ CPU cache-replacement policies using an LLM and CRC-2 ChampSim | arXiv preprint, 2026
- [CacheFit: The Rising Cost of Cache Replacement and Constraint-Driven Redesign of Last-Level Cache Replacement Policies](https://arxiv.org/abs/2610.10579): LLM-guided CPU cache-policy redesign under latency, area, and power budgets using ChampSim and HARCOM analytical cost modeling | arXiv preprint, 2026

## Industrial LLM Technical Report

<details>
<summary><b>Before 2024</b></summary>

- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) – Google / DeepMind (Apr 2022)
- [GLM-130B: An Open Bilingual Pre-trained Model](https://arxiv.org/abs/2210.02414) – Zhipu AI (Oct 2022)
- [BLOOM: A 176B-Parameter Open-Access Multilingual Language Model](https://arxiv.org/abs/2211.05100) – BigScience (Nov 2022)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) – Meta (Feb 2023)
- [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774) – OpenAI (Mar 2023)
- [BloombergGPT: A Large Language Model for Finance](https://arxiv.org/abs/2303.17564) – Bloomberg (Mar 2023)
- [PaLM 2 Technical Report](https://arxiv.org/abs/2305.10403) – Google / DeepMind (May 2023)
- [StarCoder: may the source be with you!](https://arxiv.org/abs/2305.06161) – BigCode (May 2023)
- [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) – Meta (Jul 2023)
- [Code Llama: Open Foundation Models for Code](https://arxiv.org/abs/2308.12950) – Meta (Aug 2023)
- [Qwen Technical Report](https://arxiv.org/abs/2309.16609) – Alibaba (Sep 2023)
- [Baichuan 2: Open Large-scale Language Models](https://arxiv.org/abs/2309.10305) – Baichuan (Sep 2023)
- [Mistral 7B](https://arxiv.org/abs/2310.06825) – Mistral AI (Oct 2023)
- [Skywork: A More Open Bilingual Foundation Model](https://arxiv.org/abs/2310.19341) – Skywork (Oct 2023)
- [The Falcon Series of Open Language Models](https://arxiv.org/abs/2311.16867) – TII (Nov 2023)
- [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805) – Google / DeepMind (Dec 2023)

</details>

<details>
<summary><b>2024</b></summary>

- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) – Mistral AI (Jan 2024)
- [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954) – DeepSeek (Jan 2024)
- [DeepSeek-Coder: When the Large Language Model Meets Programming -- The Rise of Code Intelligence](https://arxiv.org/abs/2401.14196) – DeepSeek (Jan 2024)
- [Gemini 1.5: Unlocking Multimodal Understanding Across Millions of Tokens of Context](https://arxiv.org/abs/2403.05530) – Google / DeepMind (Feb 2024)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) – DeepSeek (Feb 2024)
- [OLMo: Accelerating the Science of Language Models](https://arxiv.org/abs/2402.00838) – AI2 (Feb 2024)
- [StarCoder 2 and The Stack v2: The Next Generation](https://arxiv.org/abs/2402.19173) – BigCode (Feb 2024)
- [Claude 3 Model Card](https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf) – Anthropic (Mar 2024)
- [Gemma: Open Models Based on Gemini Research and Technology](https://arxiv.org/abs/2403.08295) – Google / DeepMind (Mar 2024)
- [MM1: Methods, Analysis & Insights from Multimodal LLM Pre-training](https://arxiv.org/abs/2403.09611) – Apple (Mar 2024)
- [Grok-1 Model Release](https://x.ai/blog/grok-os) – xAI (Mar 2024)
- [DeepSeek-VL: Towards Real-World Vision-Language Understanding](https://arxiv.org/abs/2403.05525) – DeepSeek (Mar 2024)
- [Yi: Open Foundation Models by 01.AI](https://arxiv.org/abs/2403.04652) – 01.AI (Mar 2024)
- [InternLM2 Technical Report](https://arxiv.org/abs/2403.17297) – InternLM (Shanghai AI Lab) (Mar 2024)
- [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887) – AI21 Labs (Mar 2024)
- [Introducing DBRX: A New State-of-the-Art Open LLM](https://www.databricks.com/blog/introducing-dbrx-new-state-art-open-llm) – Databricks (Mar 2024)
- [Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone](https://arxiv.org/abs/2404.14219) – Microsoft (Apr 2024)
- [Command R+ Technical Overview](https://cohere.com/blog/command-r-plus-microsoft-azure) – Cohere (Apr 2024)
- [Reka Core, Flash, and Edge: A Series of Powerful Multimodal Language Models](https://arxiv.org/abs/2404.12387) – Reka (Apr 2024)
- [Snowflake Arctic: The Best LLM for Enterprise AI](https://www.snowflake.com/blog/arctic-open-efficient-foundation-language-models-snowflake/) – Snowflake (Apr 2024)
- [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395) – MiniCPM (Apr 2024)
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) – DeepSeek (May 2024)
- [Aya 23: Open Weight Releases to Further Multilingual Progress](https://arxiv.org/abs/2405.15032) – Cohere (May 2024)
- [Granite Code Models: A Family of Open Foundation Models for Code Intelligence](https://arxiv.org/abs/2405.04324) – IBM (May 2024)
- [Nemotron-4 340B Technical Report](https://arxiv.org/abs/2406.11704) – NVIDIA (Jun 2024)
- [Claude 3.5 Sonnet Model Card Addendum](https://www-cdn.anthropic.com/fed9cc193a14b84131812372d8d5857f8f304c52/Model_Card_Claude_3_Addendum.pdf) – Anthropic (Jun 2024)
- [CodeGemma: Open Code Models Based on Gemma](https://arxiv.org/abs/2406.11409) – Google / DeepMind (Jun 2024)
- [ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools](https://arxiv.org/abs/2406.12793) – Zhipu AI (Jun 2024)
- [Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models](https://arxiv.org/abs/2406.06563) – Skywork (Jun 2024)
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) – Meta (Jul 2024)
- [Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118) – Google / DeepMind (Jul 2024)
- [Apple Intelligence Foundation Language Models](https://arxiv.org/abs/2407.21075) – Apple (Jul 2024)
- [Qwen2 Technical Report](https://arxiv.org/abs/2407.10671) – Alibaba (Jul 2024)
- [Jamba-1.5: Hybrid Transformer-Mamba Models at Scale](https://arxiv.org/abs/2408.12570) – AI21 Labs (Aug 2024)
- [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191) – Alibaba (Sep 2024)
- [Qwen2.5-Coder Technical Report](https://arxiv.org/abs/2409.12186) – Alibaba (Sep 2024)
- [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060) – AI2 (Sep 2024)
- [GPT-4o System Card](https://arxiv.org/abs/2410.21276) – OpenAI (Oct 2024)
- [Hunyuan-Large: An Open-Source MoE Model with 52 Billion Activated Parameters by Tencent](https://arxiv.org/abs/2411.02265) – Tencent (Nov 2024)
- [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124) – AI2 (Nov 2024)
- [OpenAI o1 System Card](https://arxiv.org/abs/2412.16720) – OpenAI (Dec 2024)
- [Phi-4 Technical Report](https://arxiv.org/abs/2412.08905) – Microsoft (Dec 2024)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) – DeepSeek (Dec 2024)
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) – Alibaba (Dec 2024)
- [Yi-Lightning Technical Report](https://arxiv.org/abs/2412.01253) – 01.AI (Dec 2024)
- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) – AI2 (Dec 2024)

</details>

<details>
<summary><b>2025</b></summary>

- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) – DeepSeek (Jan 2025)
- [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599) – Moonshot AI (Jan 2025)
- [MiniMax-01: Scaling Foundation Models with Lightning Attention](https://arxiv.org/abs/2501.08313) – MiniMax (Jan 2025)
- [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923) – Alibaba (Feb 2025)
- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) – Google / DeepMind (Mar 2025)
- [Phi-4-reasoning Technical Report](https://arxiv.org/abs/2504.21318) – Microsoft (Apr 2025)
- [Kimi-VL Technical Report](https://arxiv.org/abs/2504.07491) – Moonshot AI (Apr 2025)
- [The Llama 4 Herd: The Beginning of a New Era of Natively Multimodal AI](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) – Meta (Apr 2025)
- [Claude 4 System Card](https://www-cdn.anthropic.com/6be99a52cb68eb70eb9572b4cafad13df32ed995.pdf) – Anthropic (May 2025)
- [Llama-Nemotron: Efficient Reasoning Models](https://arxiv.org/abs/2505.00949) – NVIDIA (May 2025)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) – Alibaba (May 2025)
- [Pangu Ultra: Pushing the Limits of Dense Large Language Models on Ascend NPUs](https://arxiv.org/abs/2505.04519) – Huawei (May 2025)
- [Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next-Generation Agentic Capabilities](https://storage.googleapis.com/deepmind-media/gemini/gemini_v2_5_report.pdf) – Google / DeepMind (Jun 2025)
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585) – MiniMax (Jun 2025)
- [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) – Moonshot AI (Jul 2025)
- [GPT-oss-120b & GPT-oss-20b Model Card](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf) – OpenAI (Aug 2025)
- [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471) – Zhipu AI (Aug 2025)
- [Qwen3-Omni Technical Report](https://arxiv.org/abs/2509.17765) – Alibaba (Sep 2025)
- [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631) – Alibaba (Nov 2025)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) – DeepSeek (Dec 2025)
- [Olmo 3](https://arxiv.org/abs/2512.13961) – Ai2 (Dec 2025)
- [INTELLECT-3: Technical Report](https://arxiv.org/abs/2512.16144) – Prime Intellect (Dec 2025)
- [NVIDIA Nemotron 3: Efficient and Open Intelligence](https://arxiv.org/abs/2512.20856) – NVIDIA (Dec 2025)

</details>

<details open>
<summary><b>2026</b></summary>

- [Falcon-H1R: Pushing the Reasoning Frontiers with a Hybrid Model for Efficient Test-Time Scaling](https://arxiv.org/abs/2601.02346) – TII (Jan 2026)
- [Qwen3-VL-Embedding and Qwen3-VL-Reranker: A Unified Framework for State-of-the-Art Multimodal Retrieval and Ranking](https://arxiv.org/abs/2601.04720) – Alibaba (Jan 2026)
- [Ministral 3](https://arxiv.org/abs/2601.08584) – Mistral AI (Jan 2026)
- [TranslateGemma Technical Report](https://arxiv.org/abs/2601.09012) – Google / DeepMind (Jan 2026)
- [Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337) – Alibaba (Jan 2026)
- [MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780) – Xiaomi (Jan 2026)
- [LongCat-Flash-Thinking-2601 Technical Report](https://arxiv.org/abs/2601.16725) – Meituan (Jan 2026)
- [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) – Zhipu AI (Feb 2026)
- [Qwen3-Coder-Next Technical Report](https://arxiv.org/abs/2603.00729) – Alibaba (Feb 2026)
- [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276) – Moonshot AI (Feb 2026)
- [Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604) – StepFun (Feb 2026)
- [Arcee Trinity Large Technical Report](https://arxiv.org/abs/2602.17004) – Arcee AI (Feb 2026)
- [Composer 2 Technical Report](https://arxiv.org/abs/2603.24477) – Cursor (Mar 2026)
- [Qwen3.5-Omni Technical Report](https://arxiv.org/abs/2604.15804) – Alibaba (Apr 2026)
- [Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence](https://arxiv.org/abs/2604.24954) – NVIDIA (Apr 2026)
- [Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2604.12374) – NVIDIA (Apr 2026)
- [An Engineering Journey Training Large Language Models at Scale on Alps: The Apertus Experience](https://arxiv.org/abs/2604.12973) – Swiss AI Initiative (Apr 2026)
- [GPT-5.5 System Card](https://deploymentsafety.openai.com/gpt-5-5) – OpenAI (Apr 2026)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) – DeepSeek (Apr 2026)
- [Granite Embedding Multilingual R2 Models](https://arxiv.org/abs/2605.13521) – IBM (May 2026)
- [The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence](https://arxiv.org/abs/2605.26494) – MiniMax (May 2026)
- [Laguna M.1/XS.2 Technical Report](https://arxiv.org/abs/2605.27605) – Poolside (May 2026)
- [Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2606.15007) – NVIDIA (Jun 2026)
- [Ling and Ring 2.6 Technical Report: Efficient and Instant Agentic Intelligence at Trillion-Parameter Scale](https://arxiv.org/abs/2606.15079) – Ant Group (Jun 2026)
- [Seed2.0 Model Card: Towards Intelligence Frontier for Real-World Complexity](https://arxiv.org/abs/2607.00248) – ByteDance (Jul 2026)
- [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770) – Google / DeepMind (Jul 2026)
- [Solar Open 2 Technical Report](https://arxiv.org/abs/2607.20062) – Upstage (Jul 2026)
- [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) – Moonshot AI (Jul 2026)
- [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146) – Google / DeepMind (Aug 2026)
- [K-EXAONE 2.0 Technical Report](https://arxiv.org/abs/2608.04505) – LG AI Research (Aug 2026)
- [Motif 3: Technical Report](https://arxiv.org/abs/2608.09119) – Motif Technologies (Aug 2026)
- [Macaron-V1: Towards Open Continual Learning with Self-Improvement and Mixture-of-LoRA](https://arxiv.org/abs/2608.09819) – Mind Lab (Aug 2026)
- [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320) – Alibaba (Aug 2026)
- [StepAudio 3 Realtime Technical Report](https://arxiv.org/abs/2609.14005) – StepFun (Sep 2026)
- [Hunyuan-A13B Technical Report](https://arxiv.org/abs/2609.27284) – Tencent (Sep 2026)
- [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959) – Xiaomi (Oct 2026)
- [Apertus 1.5: From Open Text Models to Open Multimodal Reasoners](https://arxiv.org/abs/2610.15542) – Swiss AI Initiative (Oct 2026)
- [Claude Fable 5.2 and Mythos 5.2 System Card](https://www.anthropic.com/claude-fable-5-2-mythos-5-2-system-card) – Anthropic (Nov 2026)
- [Gemini 4 Carbon Model Card](https://deepmind.google/models/model-cards/gemini-4-carbon/) – Google / DeepMind (Nov 2026)
- [K2-Horizon: A Frontier Fleet of Open Source Language Models](https://arxiv.org/abs/2611.21003) – Institute of Foundation Models (Nov 2026)
- [TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks](https://arxiv.org/abs/2611.22115) – XingChen-AGI (Nov 2026)
- [Beam Model Technical Report](https://arxiv.org/abs/2611.26358) – Reflection AI (Nov 2026)
- [LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?](https://arxiv.org/abs/2611.34821) – Shanghai AI Lab (Nov 2026)
- [GPT-6.3 Astra System Card](https://deploymentsafety.openai.com/gpt-6-3-astra) – OpenAI (Dec 2026)
- [MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484) – MiniMax (Dec 2026)
- [Claude Opus 5.6 and Claude Sonnet 5.6 System Card](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card) – Anthropic (Dec 2026)

</details>

## ML Conferences
### NeurIPS 2025

A curated collection of **[NeurIPS 2025 papers](neurips25-mlsys/)** focused on efficient systems for generative AI models. The collection includes papers on:
- [Architecture & Efficient Mechanisms](neurips25-mlsys/architecture.md) - Efficient attention, KV-cache systems, speculative decoding
- [Model Compression & Quantization](neurips25-mlsys/compression.md) - Quantization, pruning, KV cache compression
- [Inference & Serving](neurips25-mlsys/inference.md) - LLM serving, scheduling, distributed inference
- [Multi-Modal & Diffusion](neurips25-mlsys/multi-modality.md) - VLM efficiency, diffusion optimization
- [Reinforcement Learning](neurips25-mlsys/rl.md) - RL training infrastructure, policy optimization
- [Training Systems](neurips25-mlsys/training.md) - Distributed training, memory efficiency

See the **[full NeurIPS 2025 collection](neurips25-mlsys/)** for detailed categorization and paper summaries.

## LLM Frameworks
### Training
- [DeepSpeed](https://github.com/microsoft/DeepSpeed): a deep learning optimization library that makes distributed training and inference easy, efficient, and effective | Microsoft
- [Accelerate](https://huggingface.co/docs/accelerate/index) | Hugging Face
- [LLaVA](https://github.com/haotian-liu/LLaVA)
- [Megatron](https://github.com/NVIDIA/Megatron-LM) | Nvidia
- [NeMo](https://github.com/NVIDIA/NeMo) | Nvidia
- [torchtitan](https://github.com/pytorch/torchtitan) | PyTorch
- [torchtune](https://github.com/pytorch/torchtune): PyTorch-native fine-tuning library for LLMs with minimal dependencies | PyTorch
- [veScale](https://github.com/volcengine/vescale) | ByteDance
- [DeepSeek Open Infra](https://github.com/deepseek-ai/open-infra-index)
- [VeOmni](https://github.com/ByteDance-Seed/VeOmni): Scaling any Modality Model Training  
- [Cornstarch](https://github.com/cornstarch-org/Cornstarch): Distributed Multimodal Training Must Be Multimodality-Aware | UMich
- [GPT-NeoX](https://github.com/EleutherAI/gpt-neox): Model-parallel autoregressive LLM training combining Megatron and DeepSpeed | EleutherAI
- [nanotron](https://github.com/huggingface/nanotron): Minimalistic 3D-parallel (tensor/pipeline/data) LLM training framework | Hugging Face
- [litgpt](https://github.com/lightning-ai/litgpt): 20+ LLM implementations with pre-training and fine-tuning recipes | Lightning AI
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory): Unified efficient fine-tuning of 100+ LLMs and VLMs via LoRA, full fine-tuning, and RL methods | ACL' 24
- [Unsloth](https://github.com/unslothai/unsloth): 2-5x faster LLM fine-tuning with ~80% less memory via custom Triton/CUDA kernels


- **Post-Training**
  - [PEFT](https://github.com/huggingface/peft): Parameter-efficient fine-tuning library (LoRA, QLoRA, Prompt Tuning, IA3, etc.) | Hugging Face
  - [TRL](https://github.com/huggingface/trl): Transformers Reinforcement Learning
  - [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF): An Easy-to-use, Scalable and High-performance RLHF Framework based on Ray
  - [VeRL](https://github.com/volcengine/verl): Volcano Engine Reinforcement Learning for LLMs
  - [rLLM](https://github.com/agentica-project/rllm): Reinforcement Learning for Language Agents
  - [SkyRL](https://github.com/NovaSky-AI/SkyRL): A Modular Full-stack RL Library for LLMs
  - [AReal](https://github.com/inclusionAI/AReaL): Distributed RL System for LLM Reasoning
  - [ROLL](https://github.com/alibaba/ROLL): Reinforcement Learning Optimization for Large-Scale Learning
  - [slime](https://github.com/THUDM/slime): a LLM post-training framework aiming for RL Scaling
  - [RAGEN](https://github.com/RAGEN-AI/RAGEN): Training Agents by Reinforcing Reasoning
  - [Agent Lightning](https://arxiv.org/pdf/2508.03680): Train ANY AI Agents with Reinforcement Learning
  - [LMFlow](https://github.com/OptimalScale/LMFlow): Extensible toolkit for fine-tuning and inference of large foundation models
  - [NeMo-Aligner](https://github.com/NVIDIA/NeMo-Aligner): Scalable alignment toolkit for SFT, PPO, DPO, and SteerLM on NeMo | Nvidia
 
  
### Serving
- [llama.cpp](https://github.com/ggml-org/llama.cpp): LLM inference in C/C++ with GGUF quantization; supports CPU, Metal, CUDA, and wide hardware
- [Ollama](https://github.com/ollama/ollama): Local LLM serving with model management and OpenAI-compatible API
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | Nvidia
- [Triton Inference Server](https://github.com/triton-inference-server/server): Production multi-framework model serving platform with dynamic batching | Nvidia
- [Ray-LLM](https://github.com/ray-project/ray-llm) | Ray
- [TGI](https://huggingface.co/docs/text-generation-inference/en/index) | Hugging Face
- [vLLM](https://github.com/vllm-project/vllm) | UCB
- [SGLang](https://github.com/sgl-project/sglang) | UCB
- [LMDeploy](https://github.com/InternLM/lmdeploy): LLM compression, deployment, and serving toolkit with TurboMind persistent batching engine | InternLM
- [LightLLM](https://github.com/ModelTC/lightllm): Lightweight Python LLM serving with tri-process architecture decoupling prefill and decode
- [DeepSpeed-MII](https://github.com/microsoft/DeepSpeed-MII): Low-latency, high-throughput LLM inference powered by DeepSpeed | Microsoft
- [CTranslate2](https://github.com/OpenNMT/CTranslate2): Fast C++/Python inference engine for Transformer models with int8/int16 quantization | OpenNMT
- [Petals](https://github.com/bigscience-workshop/petals): Distributed LLM inference and fine-tuning across volunteer GPUs in a BitTorrent-like fashion | ACL' 23
- [KV Transformers](https://github.com/kvcache-ai/ktransformers)
- [Dynamo](https://github.com/ai-dynamo/dynamo): A Datacenter Scale Distributed Inference Serving Framework | Nvidia
- [LMCache](https://github.com/LMCache/LMCache): Supercharge Your LLM with the Fastest KV Cache Layer
- [aibrix](https://github.com/vllm-project/aibrix): Cost-efficient pluggable infrastructure for GenAI inference (KV cache routing, autoscaling, disaggregated prefill) | vLLM Project
 

## [ML Systems](mlsystems.md)


## Survey Paper
- [Efficient Large Language Models: A Survey](https://arxiv.org/abs/2312.03863)
- [Challenges and Applications of Large Language Models](https://arxiv.org/pdf/2307.10169.pdf)
- [Beyond Efficiency: A Systematic Survey of Resource-Efficient Large Language Models](https://arxiv.org/abs/2401.00625)
- [Towards Efficient Generative Large Language Model Serving: A Survey from Algorithms to Systems](https://arxiv.org/abs/2312.15234)
- [Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization](https://arxiv.org/abs/2607.08057) | ACL' 26 Findings

## LLM Benchmark / Leaderboard ? Traces
-  [LLM Energy Leaderboard](https://ml.energy/leaderboard) | Umich
-  [LLM-Perf Leaderboard](https://huggingface.co/spaces/optimum/llm-perf-leaderboard) | HuggingFace
-  [Aviary Explorer](https://aviary.anyscale.com/) | Anyscale
-  [Open LLM Leaderboard](https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard) | HuggingFace
-  [HELM](https://crfm.stanford.edu/helm/latest/) | Stanford
-  [LMSYS](https://chat.lmsys.org) | UCB
-  [Towards Efficient and Reliable LLM Serving: A Real-World Workload Study](https://arxiv.org/abs/2401.17644)
-  [FlashInfer-Bench / LLMInfer-Bench: Benchmarking LLM Inference Kernels and Systems](https://mlsys.org/virtual/2026/poster/3609) | MLSys' 26
-  [DriftBench: Measuring and Predicting Infrastructure Drift in LLM Serving Systems](https://mlsys.org/virtual/2026/oral/3799) | MLSys' 26
-  [Charon: A Unified Simulator for LLM Training and Inference](https://mlsys.org/virtual/2026/poster/3638) | MLSys' 26
-  [ProfInfer: eBPF-based Fine-Grained LLM Inference Profiler](https://mlsys.org/virtual/2026/oral/3740) | MLSys' 26
-  [Frontier](https://arxiv.org/abs/2605.21312): Towards Comprehensive and Accurate LLM Inference Simulation
-  [XPerf](https://arxiv.org/abs/2608.20370): Benchmarking LLM Serving Systems for Agentic AI Workloads
-  [AgentReplay](https://arxiv.org/abs/2609.32283): Token-Wise Trace Replay for Fair Serving System Performance Benchmarking

## Related ML Readings
- [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)
- [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/)
- [The Transformer Family Version 2.0](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)
- [Full Stack Optimization of Transformer Inference](https://arxiv.org/pdf/2302.14017.pdf): a Survey | UCB
- [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook): The Secrets to Building World-Class LLMs | Hugging Face
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): Training LLMs on GPU Clusters | Hugging Face

## MLSys Courses
- Systems for Machine Learning | (Stanford)[https://cs229s.stanford.edu/fall2023/]
- Systems for Generative AI | (Umich)[https://github.com/mosharaf/eecs598/tree/w24-genai]
- Systems for AI - LLMs | (GT)[https://cs8803-sp24.anand-iyer.com/]


## Other Reading
- [A curated list of Large Language Model](https://github.com/Hannibal046/Awesome-LLM)
- [AI systems paper list](https://github.com/lambda7xx/awesome-AI-system)
- [A baseline repository of Auto-Parallelism in Training Neural Networks](https://github.com/ConnollyLeon/awesome-Auto-Parallelism)
- [Numbers every LLM Developer should know](https://github.com/ray-project/llm-numbers)
- [100,000 H100 Clusters:](https://www.semianalysis.com/p/100000-h100-clusters-power-network) Power, Network Topology, Ethernet vs InfiniBand, Reliability, Failures, Checkpointing
- [OpenAI Keynote on Building Scalable AI Infrastructure](https://www.servethehome.com/openai-keynote-on-building-scalable-ai-infrastructure/)
- [Awesome ML SYS Tutorial](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/tree/main)
