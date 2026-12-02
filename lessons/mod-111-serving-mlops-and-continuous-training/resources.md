# Resources for mod-111-serving-mlops-and-continuous-training

Primary references cited by the chapters. Links go to the original paper, tool documentation, or engineering-blog source wherever possible.

## Latency budget and tail latency (chapter 01)

- Dean, Barroso. *The Tail at Scale.* Communications of the ACM, 2013. [DOI](https://doi.org/10.1145/2408776.2408794) · [PDF](https://research.google/pubs/pub40801/)
- Beyer, Jones, Petoff, Murphy (eds.). *Site Reliability Engineering: How Google Runs Production Systems.* O'Reilly, 2016. [Online book](https://sre.google/sre-book/table-of-contents/)
- Beyer, Murphy, Rensin, Kawahara, Thorne (eds.). *The Site Reliability Workbook.* O'Reilly, 2018. [Online book](https://sre.google/workbook/table-of-contents/) — SLO burn-rate alert practice.
- OpenTelemetry. *Specification and SDKs.* [Site](https://opentelemetry.io/docs/)
- Prometheus. *Documentation.* [Site](https://prometheus.io/docs/)

## Embedding tables, TorchRec, HPS (chapter 02)

- Naumov, Mudigere, Shi, Huang, Sundaraman, Park, Wang, Gupta, Wu, Azzolini, Dzhulgakov, Mallevich, Cherniavskii, Lu, Krishnamoorthi, Yu, Kondratenko, Pereira, Chen, Chen, Rao, Jia, Xiong, Smelyanskiy. *Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM).* arXiv 2019. [arXiv](https://arxiv.org/abs/1906.00091)
- Ivchenko, Van Der Staay, Taylor, Liu, Feng, Kreymer, Anirudh, Puhrsch. *TorchRec: a PyTorch Domain Library for Recommendation Systems.* RecSys 2022 Industry Track (demo and companion paper). [RecSys 2022](https://recsys.acm.org/recsys22/) · [Repo](https://github.com/pytorch/torchrec) · [Docs](https://pytorch.org/torchrec/)
- Mudigere, Hao, Huang, Jia, Tulloch, Sridharan, Liu, Ozdal, Nie, Park, Luo, Yang, Gao, Ivchenko, Basant, Hu, Yang, Naumov, Dzhulgakov, Xiong, Smelyanskiy. *Software-Hardware Co-design for Fast and Scalable Training of Deep Learning Recommendation Models (Neo / ZionEX).* ISCA 2022. [arXiv](https://arxiv.org/abs/2104.05158)
- NVIDIA Merlin. *HugeCTR Hierarchical Parameter Server (HPS) documentation.* [Docs](https://nvidia-merlin.github.io/HugeCTR/main/hierarchical_parameter_server/) · [Repo](https://github.com/NVIDIA-Merlin/HugeCTR)
- NVIDIA Merlin. *Merlin ecosystem (Models, NVTabular, Systems).* [Site](https://developer.nvidia.com/merlin) · [Repo](https://github.com/NVIDIA-Merlin)
- NVIDIA. *SparseOperationsKit (SOK) for TensorFlow sparse embedding ops.* [Repo](https://github.com/NVIDIA-Merlin/HugeCTR/tree/main/sparse_operation_kit)
- Khudia, Huang, Basant, Smelyanskiy, Jia. *FBGEMM: Facebook General Matrix Multiplication for Server-Side Inference.* 2021. [Repo](https://github.com/pytorch/FBGEMM)
- Liu, Zhang, Ma, Wang, Ma. *Monolith: Real Time Recommendation System With Collisionless Embedding Table.* RecSys Workshop on Large Scale RecSys, 2022. [arXiv](https://arxiv.org/abs/2209.07663)

## ANN serving at billion scale (chapter 03)

- Johnson, Douze, Jégou. *Billion-scale similarity search with GPUs.* IEEE Transactions on Big Data, 2019 (FAISS). [arXiv](https://arxiv.org/abs/1702.08734) · [Repo](https://github.com/facebookresearch/faiss) · [Wiki](https://github.com/facebookresearch/faiss/wiki)
- Guo, Sun, Lindgren, Geng, Simcha, Chern, Kumar. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization.* ICML 2020 (ScaNN). [arXiv](https://arxiv.org/abs/1908.10396) · [Repo](https://github.com/google-research/google-research/tree/master/scann)
- Malkov, Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 2018 (HNSW). [arXiv](https://arxiv.org/abs/1603.09320) · [hnswlib](https://github.com/nmslib/hnswlib)
- Jayaram Subramanya, Devvrit, Kadekodi, Krishnaswamy, Simhadri. *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node.* NeurIPS 2019. [PDF](https://proceedings.neurips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf)
- Chen, Zhang, Zhang, Xu, Wang, Tan, Chu. *SPANN: Highly-efficient Billion-scale Approximate Nearest Neighborhood Search.* NeurIPS 2021. [arXiv](https://arxiv.org/abs/2111.08566)
- Vespa. *Documentation, HNSW approximate nearest neighbour, hybrid ranking.* [Docs](https://docs.vespa.ai/) · [Repo](https://github.com/vespa-engine/vespa) · [Engineering blog](https://blog.vespa.ai/)
- Qdrant. *Documentation.* [Site](https://qdrant.tech/documentation/) · [Repo](https://github.com/qdrant/qdrant)
- Milvus. *Documentation.* [Site](https://milvus.io/docs) · [Repo](https://github.com/milvus-io/milvus)
- Weaviate. *Documentation.* [Site](https://weaviate.io/developers/weaviate) · [Repo](https://github.com/weaviate/weaviate)
- Aumüller, Bernhardsson, Faithfull. *ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms.* Information Systems, 2020. [DOI](https://doi.org/10.1016/j.is.2019.02.006) · [Site](https://ann-benchmarks.com/)

## Inference servers (chapter 04)

- NVIDIA Triton Inference Server. *Documentation and GitHub.* [Docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/) · [Repo](https://github.com/triton-inference-server/server)
- NVIDIA TensorRT. *Documentation.* [Docs](https://docs.nvidia.com/deeplearning/tensorrt/)
- TorchServe. *Documentation.* [Docs](https://pytorch.org/serve/) · [Repo](https://github.com/pytorch/serve)
- TensorFlow Serving. *Documentation.* [Docs](https://www.tensorflow.org/tfx/guide/serving) · [Repo](https://github.com/tensorflow/serving)
- ONNX Runtime. *Documentation.* [Docs](https://onnxruntime.ai/docs/) · [Repo](https://github.com/microsoft/onnxruntime)
- ONNX. *Open Neural Network Exchange spec.* [Site](https://onnx.ai/) · [Repo](https://github.com/onnx/onnx)
- PyTorch. *`torch.export` and AOTInductor documentation.* [torch.export tutorial](https://pytorch.org/tutorials/intermediate/torch_export_tutorial.html) · [AOTInductor](https://pytorch.org/docs/stable/torch.compiler_aot_inductor.html)
- PyTorch. *TorchScript (predecessor).* [Docs](https://pytorch.org/docs/stable/jit.html)
- OpenVINO. *Toolkit documentation (Intel inference runtime).* [Docs](https://docs.openvino.ai/) · [Repo](https://github.com/openvinotoolkit/openvino)

## Continuous training and backfill-safe deploy (chapter 05)

- Liu et al. *Monolith* (above).
- Sculley, Holt, Golovin, Davydov, Phillips, Ebner, Chaudhary, Young, Crespo, Dennison. *Hidden Technical Debt in Machine Learning Systems.* NeurIPS 2015. [PDF](https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf)
- Breck, Zinkevich, Polyzotis, Whang, Roy. *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction.* IEEE Big Data 2017. [DOI](https://doi.org/10.1109/BigData.2017.8258038) · [PDF](https://research.google/pubs/pub46555/)
- Polyzotis, Roy, Whang, Zinkevich. *Data Lifecycle Challenges in Production Machine Learning: A Survey.* SIGMOD Record, 2018. [PDF](https://research.google/pubs/pub46178/)
- Zhang, Ma, Mao, Liu, Liu, Pan, Pang, Zheng, Shi, Hou, Yuan, Chen, Han, Luo, Liu, Cao, Liu, Han, Liu. *XDL: an Industrial Deep Learning Framework for High-dimensional Sparse Data.* KDD 2019 DLP Workshop. [arXiv](https://arxiv.org/abs/1908.05376)
- Feast. *Feature store documentation.* [Site](https://feast.dev/) · [Repo](https://github.com/feast-dev/feast)
- Tecton. *Feature platform engineering blog.* [Blog](https://www.tecton.ai/blog/)

## Release gates, canary, shadow, rollback (chapter 06)

- MLflow. *Documentation and Model Registry.* [Docs](https://mlflow.org/docs/latest/index.html) · [Model Registry](https://mlflow.org/docs/latest/model-registry.html) · [Repo](https://github.com/mlflow/mlflow)
- Weights & Biases. *Documentation.* [Docs](https://docs.wandb.ai/)
- Argo CD. *Progressive-delivery GitOps for Kubernetes.* [Site](https://argo-cd.readthedocs.io/)
- Argo Rollouts. *Progressive-delivery operator.* [Site](https://argoproj.github.io/argo-rollouts/)
- Flagger. *Progressive-delivery operator.* [Site](https://flagger.app/)
- Kubeflow. *Workflow and model-serving platform.* [Site](https://www.kubeflow.org/)
- Beyer et al. *Site Reliability Engineering* (above) — canarying and error budgets.
- Humble, Farley. *Continuous Delivery: Reliable Software Releases through Build, Test, and Deployment Automation.* Addison-Wesley, 2010.
- Tang, Agarwal, O'Brien, Meyer. *Overlapping Experiment Infrastructure: More, Better, Faster Experimentation.* KDD 2010 (Google). [PDF](https://research.google/pubs/pub36500/)
- Kohavi, Deng, Longbotham, Xu. *Seven Rules of Thumb for Web Site Experimenters.* KDD 2014. [PDF](https://ai.stanford.edu/~ronnyk/2014SevenRulesOfThumbWebSiteExperiments.pdf)

## Benchmarking against MLPerf DLRM (chapter 07)

- MLCommons. *MLPerf Training benchmark.* [Site](https://mlcommons.org/benchmarks/training/) · [Results](https://mlcommons.org/benchmarks/training/results/) · [Repo](https://github.com/mlcommons/training)
- MLCommons. *MLPerf Inference benchmark.* [Site](https://mlcommons.org/benchmarks/inference/) · [Results](https://mlcommons.org/benchmarks/inference/results/) · [Repo](https://github.com/mlcommons/inference)
- Mattson, Cheng, Diamos, Coleman, Micikevicius, Patterson, Tang, Wei, Bailis, Bittorf, Brooks, Chen, Dutta, Gupta, Hazelwood, Hock, Huang, Kang, Kanter, Kumar, Liao, Narayanan, Oguntebi, Pekhimenko, Pentecost, Janapa Reddi, Robie, St John, Wu, Xu, Young, Zaharia. *MLPerf Training Benchmark.* MLSys 2020. [arXiv](https://arxiv.org/abs/1910.01500)
- Reddi, Cheng, Kanter, Mattson, Schmuelling, Wu, Anderson, Breughe, Charlebois, Chou, Chukka, Coleman, Davis, Deng, Diamos, Duke, Fick, Gardner, Hubara, Idgunji, Jablin, Jiao, St John, Kanwar, Lee, Liao, Lokhmotov, Massa, Meng, Micikevicius, Osborne, Pekhimenko, Rajan, Sequeira, Sirasao, Sun, Tang, Thomson, Wei, Wu, Xu, Yamada, Yu, Yuan, Zhong, Zhang, Zhou. *MLPerf Inference Benchmark.* ISCA 2020. [arXiv](https://arxiv.org/abs/1911.02549)
- Criteo. *1 TB Click Logs Dataset.* [Site](https://ailab.criteo.com/download-criteo-1tb-click-logs-dataset/)

## Boundaries to peer tracks (chapter 08)

- Google Research. *TFX: A TensorFlow-Based Production-Scale Machine Learning Platform.* KDD 2017 industry track. [PDF](https://research.google/pubs/pub46484/)
- Uber Engineering. *Michelangelo and feature store engineering posts.* [Blog](https://www.uber.com/blog/michelangelo-machine-learning-platform/)
- Meta Engineering. *FBLearner Flow, PyTorch at scale.* [Blog](https://engineering.fb.com/)
- Chen et al. *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning.* OSDI 2018. [arXiv](https://arxiv.org/abs/1802.04799)
- NVIDIA. *Triton + Kubernetes reference architectures.* [Docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/customization_guide/deploy.html)

## Supporting references and industry engineering posts

- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016. [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- Meta Engineering. *TorchRec, FBGEMM, and DLRM at scale.* [Blog](https://engineering.fb.com/)
- Netflix Technology Blog. *Serving and personalisation.* [Medium](https://netflixtechblog.com/)
- Spotify Engineering. *Annoy, home feed.* [Blog](https://engineering.atspotify.com/)
- Airbnb Engineering. *Listings embeddings and search.* [Medium](https://medium.com/airbnb-engineering)
- Google Research. *Blogs on recsys and systems.* [Blog](https://research.google/blog/)
- Vespa Engineering. *Hybrid retrieval, tensor compute.* [Blog](https://blog.vespa.ai/)
- Pinterest Engineering. *PinSage, serving at scale.* [Medium](https://medium.com/pinterest-engineering)
- NVIDIA Developer Blog. *Merlin, HPS, Triton case studies.* [Blog](https://developer.nvidia.com/blog/)
