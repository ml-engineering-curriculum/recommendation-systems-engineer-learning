# Resources for mod-103-features-feature-stores-and-parity

Primary references cited by the chapters. Links go to the original paper, book, tool documentation, or engineering-blog source wherever possible.

## Feature hierarchy and freshness SLAs (chapter 01)

- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016. [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- Ying, He, Chen, Eksombatchai, Hamilton, Leskovec. *Graph Convolutional Neural Networks for Web-Scale Recommender Systems (PinSage).* KDD 2018. [arXiv](https://arxiv.org/abs/1806.01973)
- Naumov et al. *Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM).* arXiv 2019. [arXiv](https://arxiv.org/abs/1906.00091)
- Mudigere et al. *Software-Hardware Co-design for Fast and Scalable Training of Deep Learning Recommendation Models.* ISCA 2022. [arXiv](https://arxiv.org/abs/2104.05158)
- Liu et al. *Monolith: Real Time Recommendation System With Collisionless Embedding Table.* arXiv 2022. [arXiv](https://arxiv.org/abs/2209.07663)
- Gomez-Uribe, Hunt. *The Netflix Recommender System.* ACM TMIS 2015. [DOI](https://dl.acm.org/doi/10.1145/2843948)

## Event-schema contract (chapter 02)

- Confluent. *Schema Registry documentation.* [Docs](https://docs.confluent.io/platform/current/schema-registry/index.html)
- Apicurio. *Schema Registry.* [Site](https://www.apicur.io/registry/)
- Apache Avro specification. [Docs](https://avro.apache.org/docs/)
- Protocol Buffers. [Docs](https://protobuf.dev/)
- `buf`. *Breaking-change detection for Protobuf.* [Site](https://buf.build/)
- Akidau, Chambers, Chernyak, Fernández-Moctezuma, Lax, McVeety, Mills, Nordstrom, Whittle. *The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing.* VLDB 2015. [PDF](https://research.google.com/pubs/archive/43864.pdf)
- Carbone, Katsifodimos, Ewen, Markl, Haridi, Tzoumas. *Apache Flink: Stream and Batch Processing in a Single Engine.* IEEE Data Engineering Bulletin, 2015. [PDF](http://sites.computer.org/debull/A15dec/p28.pdf)
- Kreps. *Questioning the Lambda Architecture.* O'Reilly, 2014. [Article](https://www.oreilly.com/radar/questioning-the-lambda-architecture/)
- Confluent Kafka. [Docs](https://docs.confluent.io/)
- Apache Kafka. [Docs](https://kafka.apache.org/documentation/)
- EU Digital Services Act (Regulation 2022/2065), Articles 27 and 38. [Eur-Lex](https://eur-lex.europa.eu/eli/reg/2022/2065/oj)
- EU AI Act (Regulation 2024/1689), Annex III. [Eur-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)
- NYC Local Law 144 of 2021 (automated employment decision tools). [Site](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page)

## Batch feature pipelines on Spark + NVTabular (chapter 03)

- Zaharia et al. *Apache Spark: A Unified Engine for Big Data Processing.* Communications of the ACM, 2016. [DOI](https://doi.org/10.1145/2934664)
- Apache Spark. *MLlib and DataFrames API.* [Docs](https://spark.apache.org/docs/latest/)
- NVIDIA Merlin. *NVTabular documentation.* [Docs](https://nvidia-merlin.github.io/NVTabular/) · [Repo](https://github.com/NVIDIA-Merlin/NVTabular)
- NVIDIA Merlin. *Project overview.* [Docs](https://developer.nvidia.com/merlin)
- Oldridge et al. *Merlin: A GPU Accelerated Recommendation Framework.* [Overview](https://developer.nvidia.com/blog/accelerating-recommender-systems-training-with-nvidia-merlin-open-beta/)
- Apache Iceberg. *Specification and documentation.* [Site](https://iceberg.apache.org/)
- Armbrust et al. *Delta Lake: High-Performance ACID Table Storage over Cloud Object Stores.* VLDB 2020. [PDF](http://www.vldb.org/pvldb/vol13/p3411-armbrust.pdf)
- Apache Hudi. *Documentation.* [Site](https://hudi.apache.org/)
- Marz, Warren. *Big Data: Principles and Best Practices of Scalable Realtime Data Systems.* Manning, 2015. [Publisher](https://www.manning.com/books/big-data)

## Streaming feature pipelines on Kafka + Flink (chapter 04)

- Carbone, Fóra, Ewen, Haridi, Tzoumas. *Lightweight Asynchronous Snapshots for Distributed Dataflows.* arXiv 2015. [arXiv](https://arxiv.org/abs/1506.08603)
- Apache Flink. *Documentation, Event Time & Watermarks.* [Docs](https://nightlies.apache.org/flink/flink-docs-release-1.18/docs/concepts/time/)
- Apache Flink. *RocksDB state backend.* [Docs](https://nightlies.apache.org/flink/flink-docs-release-1.18/docs/ops/state/state_backends/)
- Chandy, Lamport. *Distributed Snapshots: Determining Global States of Distributed Systems.* ACM TOCS 1985. [DOI](https://doi.org/10.1145/214451.214456)
- Apache Kafka. *Documentation, exactly-once semantics.* [Docs](https://kafka.apache.org/documentation/#semantics)
- Redis. *Documentation.* [Site](https://redis.io/docs/)
- Amazon DynamoDB. *Developer guide.* [Docs](https://docs.aws.amazon.com/dynamodb/)
- Google Cloud Bigtable. *Documentation.* [Docs](https://cloud.google.com/bigtable/docs)
- Apache Cassandra. *Documentation.* [Site](https://cassandra.apache.org/)
- ScyllaDB. *Documentation.* [Site](https://www.scylladb.com/)

## Feature store — Feast and managed comparators (chapter 05)

- Feast. *Open-source feature store.* [Site](https://feast.dev/) · [Docs](https://docs.feast.dev/) · [Repo](https://github.com/feast-dev/feast)
- Feast is a Linux Foundation AI & Data project. [LF AI & Data](https://lfaidata.foundation/projects/feast/)
- Tecton. *Documentation.* [Site](https://docs.tecton.ai/)
- Hermann, Del Balso. *Meet Michelangelo: Uber's Machine Learning Platform.* Uber Engineering, 2017. [Article](https://www.uber.com/blog/michelangelo-machine-learning-platform/)
- Uber. *Michelangelo Palette: A Feature Engineering Platform at Uber.* Uber Engineering, 2022. [Article](https://www.uber.com/blog/michelangelo-machine-learning-platform-3-0/)
- AWS. *SageMaker Feature Store Developer Guide.* [Docs](https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store.html)
- Google Cloud. *Vertex AI Feature Store.* [Docs](https://cloud.google.com/vertex-ai/docs/featurestore)
- Databricks. *Feature Engineering in Unity Catalog.* [Docs](https://docs.databricks.com/en/machine-learning/feature-store/index.html)
- Huyen. *Designing Machine Learning Systems.* O'Reilly, 2022, chapters 5–6. [Publisher](https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/)

## Point-in-time correctness and training-set assembly (chapter 06)

- Snowflake. *ASOF JOIN documentation.* [Docs](https://docs.snowflake.com/en/sql-reference/constructs/asof-join)
- BigQuery. *AS OF temporal-clause and point-in-time joins.* [Docs](https://cloud.google.com/bigquery/docs/)
- DuckDB. *ASOF join.* [Docs](https://duckdb.org/docs/guides/sql_features/asof_join)
- Apache Spark. *Delta `AS OF` and ASOF JOIN.* [Docs](https://spark.apache.org/docs/3.5.0/sql-ref-syntax-qry-select-join.html)
- Feast. *Historical retrieval (`get_historical_features`).* [Docs](https://docs.feast.dev/getting-started/concepts/feature-retrieval)
- Huyen. *Designing Machine Learning Systems.* O'Reilly, 2022, chapter on training data.

## Online/offline parity and the closed-loop audit (chapter 07)

- Zinkevich. *Rules of Machine Learning: Best Practices for ML Engineering.* Google, 2017. [PDF](https://developers.google.com/machine-learning/guides/rules-of-ml)
- Caveness, Polyzotis, Rouhani, Whang, Zhang. *TensorFlow Data Validation: Data Analysis and Validation in Continuous ML Pipelines.* SysML 2020. [PDF](https://mlsys.org/Conferences/2020/doc/2020/6.pdf) · [TFX docs](https://www.tensorflow.org/tfx/data_validation/get_started)
- Breck, Polyzotis, Roy, Whang, Zinkevich. *Data Validation for Machine Learning.* SysML 2019. [PDF](https://mlsys.org/Conferences/2019/doc/2019/167.pdf)
- Great Expectations. *Open-source data-quality framework.* [Docs](https://docs.greatexpectations.io/)
- Joachims, Swaminathan, Schnabel. *Unbiased Learning-to-Rank with Biased Feedback.* WSDM 2017. [arXiv](https://arxiv.org/abs/1608.04468)
- Sculley et al. *Hidden Technical Debt in Machine Learning Systems.* NeurIPS 2015. [PDF](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf)

## Feature datasheets and model cards (chapter 08)

- Gebru, Morgenstern, Vecchione, Vaughan, Wallach, Daumé III, Crawford. *Datasheets for Datasets.* Communications of the ACM, 2021. [arXiv](https://arxiv.org/abs/1803.09010) · [CACM](https://cacm.acm.org/research/datasheets-for-datasets/)
- Mitchell, Wu, Zaldivar, Barnes, Vasserman, Hutchinson, Spitzer, Raji, Gebru. *Model Cards for Model Reporting.* FAT* 2019. [arXiv](https://arxiv.org/abs/1810.03993)
- Google. *Model Cards toolkit.* [Repo](https://github.com/tensorflow/model-card-toolkit)
- Pushkarna, Zaldivar, Kjartansson. *Data Cards: Purposeful and Transparent Dataset Documentation for Responsible AI.* FAccT 2022. [arXiv](https://arxiv.org/abs/2204.01075)
- Barocas, Guo, Kamar, Krones, Morris, Vaughan, Wadsworth, Wallach. *Designing Disaggregated Evaluations of AI Systems: Choices, Considerations, and Tradeoffs.* AIES 2021. [arXiv](https://arxiv.org/abs/2103.06076)

## Boundary to `ai-infra-ml-platform` (chapter 09)

- Feast. *Deployment and architecture.* [Docs](https://docs.feast.dev/how-to-guides/running-feast-in-production)
- Databricks. *Platform architecture.* [Docs](https://www.databricks.com/product/data-intelligence-platform)
- Meta. *Open-source engineering on recsys infrastructure (TorchRec).* [Repo](https://github.com/pytorch/torchrec)
- LinkedIn. *Feathr feature store overview.* [Repo](https://github.com/feathr-ai/feathr)

## Datasets and open resources

- GroupLens. *MovieLens-25M dataset.* [Site](https://grouplens.org/datasets/movielens/25m/)
- Harper, Konstan. *The MovieLens Datasets: History and Context.* ACM TiiS 2015. [DOI](https://doi.org/10.1145/2827872)
- Hou et al. *Bridging Language and Items for Retrieval and Recommendation (Amazon Reviews 2023).* arXiv 2024. [arXiv](https://arxiv.org/abs/2403.03952) · [Dataset](https://amazon-reviews-2023.github.io/)
- Yelp Open Dataset. [Site](https://www.yelp.com/dataset)
- Taobao `ad display/click` and `user_behavior` benchmarks. [Site](https://tianchi.aliyun.com/dataset)

## Industry engineering posts (context)

- Pinterest Engineering. *Applied ML / Home feed / embedding infrastructure.* [Medium](https://medium.com/pinterest-engineering)
- LinkedIn Engineering. *Feathr and platform posts.* [Blog](https://engineering.linkedin.com/blog/)
- Meta Engineering. *Recommendations and feature-platform posts.* [Blog](https://engineering.fb.com/)
- Netflix Technology Blog. [Medium](https://netflixtechblog.com/)
- Spotify Engineering. [Blog](https://engineering.atspotify.com/)
- DoorDash Engineering. [Blog](https://doordash.engineering/)
- Instacart Engineering. [Medium](https://tech.instacart.com/)
- Airbnb Engineering. [Medium](https://medium.com/airbnb-engineering)
- Uber Engineering. *Michelangelo, Palette, feature-platform updates.* [Blog](https://www.uber.com/blog/engineering/)
