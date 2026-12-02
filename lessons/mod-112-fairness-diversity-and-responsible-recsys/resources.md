# Resources for mod-112-fairness-diversity-and-responsible-recsys

Primary references cited by the chapters. Links go to the original paper, dataset, library documentation, or statutory text wherever possible.

## Module framing (chapter 01)

- *This chapter is a framing document and composes references used in chapters 02 – 10.* It names the boundary to:
  - `ai-risk-engineer-learning` (peer track, level 25) for governance / impossibility-proof / model-card depth.
  - `ai-privacy-engineer-learning` (peer track, level 25) for DP / FL / PET depth.
  - mod-113 of this track for the staff-scope reframing.
- Burrell. *How the machine "thinks": Understanding opacity in machine learning algorithms.* Big Data & Society 2016. [paper](https://journals.sagepub.com/doi/10.1177/2053951715622512) (background on recommender opacity as the regulatory motivator).

## Exposure fairness (chapter 02)

- Singh, Joachims. *Fairness of Exposure in Rankings.* KDD 2018. [arXiv](https://arxiv.org/abs/1802.07281)
- Biega, Gummadi, Weikum. *Equity of Attention: Amortizing Individual Fairness in Rankings.* SIGIR 2018. [arXiv](https://arxiv.org/abs/1805.01788)
- Diaz, Mitra, Ekstrand, Biega, Carterette. *Evaluating Stochastic Rankings with Expected Exposure.* CIKM 2020. [arXiv](https://arxiv.org/abs/2004.13157)
- Singh, Joachims. *Policy Learning for Fairness in Ranking.* NeurIPS 2019. [arXiv](https://arxiv.org/abs/1902.04056)
- Yang, Stoyanovich. *Measuring Fairness in Ranked Outputs.* SSDBM 2017. [arXiv](https://arxiv.org/abs/1610.08559)
- Zehlike, Yang, Stoyanovich. *Fairness in Ranking, Part I and II.* ACM Computing Surveys 2022. [Part I arXiv](https://arxiv.org/abs/2103.14000) · [Part II arXiv](https://arxiv.org/abs/2103.14121)
- Zehlike, Bonchi, Castillo, Hajian, Megahed, Baeza-Yates. *FA\*IR: A Fair Top-k Ranking Algorithm.* CIKM 2017. [arXiv](https://arxiv.org/abs/1706.06368)
- Google OR-Tools (for LP-based rerankers). [Site](https://developers.google.com/optimization)

## Group fairness and impossibility (chapter 03)

- Chouldechova. *Fair prediction with disparate impact: A study of bias in recidivism prediction instruments.* Big Data 2017. [arXiv](https://arxiv.org/abs/1703.00056)
- Kleinberg, Mullainathan, Raghavan. *Inherent Trade-Offs in the Fair Determination of Risk Scores.* ITCS 2017. [arXiv](https://arxiv.org/abs/1609.05807)
- Barocas, Hardt, Narayanan. *Fairness and Machine Learning: Limitations and Opportunities.* MIT Press 2023. [Site](https://fairmlbook.org/) (full book; chapters 2 – 4 for the impossibility result).
- Hardt, Price, Srebro. *Equality of Opportunity in Supervised Learning.* NeurIPS 2016. [arXiv](https://arxiv.org/abs/1610.02413)
- Dwork, Hardt, Pitassi, Reingold, Zemel. *Fairness Through Awareness.* ITCS 2012. [arXiv](https://arxiv.org/abs/1104.3913)
- Pitoura, Stefanidis, Koutrika. *Fairness in Rankings and Recommendations: An Overview.* VLDB Journal 2022. [paper](https://link.springer.com/article/10.1007/s00778-021-00697-y)
- Ekstrand, Das, Burke, Diaz. *Fairness in Information Access Systems.* FnT in Information Retrieval 2022. [arXiv](https://arxiv.org/abs/2105.05779)
- Mehrabi, Morstatter, Saxena, Lerman, Galstyan. *A Survey on Bias and Fairness in Machine Learning.* ACM CSUR 2021. [arXiv](https://arxiv.org/abs/1908.09635)
- Imana, Korolova, Heidemann. *Auditing for Discrimination in Algorithms Delivering Job Ads.* WWW 2021. [arXiv](https://arxiv.org/abs/2104.04502) (recsys-shape audit case study).
- Elliott, Fremont, Morrison, Pantoja, Lurie. *A New Method for Estimating Race/Ethnicity and Associated Disparities Where Administrative Records Lack Self-Reported Race/Ethnicity.* Health Services Research 2008 (BISG foundation). [paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2516484/)
- CFPB. *Using publicly available information to proxy for unidentified race and ethnicity: A methodology and assessment.* Office of Research 2014. [PDF](https://files.consumerfinance.gov/f/201409_cfpb_report_proxy-methodology.pdf) (BISG methodology for fair-lending use).
- Equal Employment Opportunity Commission. *Uniform Guidelines on Employee Selection Procedures (Four-fifths rule).* 29 CFR Part 1607. [Site](https://www.eeoc.gov/employers/small-business/5-what-uniform-guidelines-employee-selection-procedures)

## Diversification (chapter 04)

- Carbonell, Goldstein. *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* SIGIR 1998. [paper](https://dl.acm.org/doi/10.1145/290941.291025)
- Chen, Chen, Zhao. *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity.* NeurIPS 2018. [arXiv](https://arxiv.org/abs/1709.05135)
- Kulesza, Taskar. *Determinantal Point Processes for Machine Learning.* Foundations and Trends in ML 2012. [arXiv](https://arxiv.org/abs/1207.6083)
- Nemhauser, Wolsey, Fisher. *An analysis of approximations for maximizing submodular set functions — I.* Mathematical Programming 1978. [paper](https://link.springer.com/article/10.1007/BF01588971)
- Clarke, Kolla, Cormack, Vechtomova, Ashkan, Büttcher, MacKinnon. *Novelty and Diversity in Information Retrieval Evaluation (α-NDCG).* SIGIR 2008. [paper](https://dl.acm.org/doi/10.1145/1390334.1390446)
- Agrawal, Gollapudi, Halverson, Ieong. *Diversifying Search Results.* WSDM 2009. [paper](https://dl.acm.org/doi/10.1145/1498759.1498766)
- Qin, Zhu. *Promoting Diversity in Recommendation by Entropy Regularizer.* IJCAI 2013. [paper](https://www.ijcai.org/Proceedings/13/Papers/386.pdf)
- Ashkan, Kveton, Berkovsky, Wen. *Optimal Greedy Diversity for Recommendation.* IJCAI 2015. [paper](https://www.ijcai.org/Proceedings/15/Papers/257.pdf)
- Vargas, Castells. *Rank and Relevance in Novelty and Diversity Metrics for Recommender Systems.* RecSys 2011. [paper](https://dl.acm.org/doi/10.1145/2043932.2043955)

## Calibrated recommendations (chapter 05)

- Steck. *Calibrated Recommendations.* RecSys 2018 (Best Paper). [paper](https://dl.acm.org/doi/10.1145/3240323.3240372)
- Steck. *Item Popularity and Recommendation Accuracy.* RecSys 2011. [paper](https://dl.acm.org/doi/10.1145/2043932.2043957) (background on the popularity-vs-utility trade-off).
- da Silva, Manzato, Durão. *Exploiting Personalized Calibration and Metrics for Fairness Recommendation.* Expert Systems with Applications 2021. [paper](https://www.sciencedirect.com/science/article/pii/S0957417421004012) (calibration-and-fairness composition).
- Kaya, Bridge. *A Comparison of Calibrated and Intent-Aware Recommendations.* RecSys 2019. [paper](https://dl.acm.org/doi/10.1145/3298689.3347045)

## Cold-start recipes (chapter 06)

- Camacho-Alves, Souza. *A Survey on Collaborative Deep Learning for Cold-Start Recommendation.* Information Processing & Management 2023. [paper](https://www.sciencedirect.com/journal/information-processing-and-management) (survey — search by title).
- Kula. *Metadata Embeddings for User and Item Cold-start Recommendations (LightFM).* RecSys CBRecSys 2015. [arXiv](https://arxiv.org/abs/1507.08439) · [Repo](https://github.com/lyst/lightfm)
- Lee, Im, Jang, Cho, Chung. *MeLU: Meta-Learned User Preference Estimator for Cold-Start Recommendation.* KDD 2019. [arXiv](https://arxiv.org/abs/1908.00413)
- Finn, Abbeel, Levine. *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (MAML).* ICML 2017. [arXiv](https://arxiv.org/abs/1703.03400)
- Harper, Konstan. *The MovieLens Datasets: History and Context.* ACM TIIS 2015. [paper](https://dl.acm.org/doi/10.1145/2827872)
- Volkovs, Yu, Poutanen. *DropoutNet: Addressing Cold Start in Recommender Systems.* NeurIPS 2017. [paper](https://papers.nips.cc/paper_files/paper/2017/hash/dbd22ba3bd0df8f385bdac3e9f8be207-Abstract.html)
- Van den Oord, Dieleman, Schrauwen. *Deep content-based music recommendation.* NeurIPS 2013. [paper](https://papers.nips.cc/paper_files/paper/2013/hash/b3ba8f1bee1238a2f37603d90b58898d-Abstract.html)
- Wu, He, Wang, Chua, Hong, Dong, Lin, Liu, Nie. *Learning to Embed Categorical Features without Embedding Tables for Recommendation.* KDD 2021. [arXiv](https://arxiv.org/abs/2010.10784) (bridging categorical features to embedding without CF data).
- Ni, Li, McAuley. *Justifying Recommendations using Distantly-Labeled Reviews and Fine-grained Aspects (Amazon Reviews dataset).* EMNLP-IJCNLP 2019. [paper](https://cseweb.ucsd.edu/~jmcauley/pdfs/emnlp19a.pdf) · [Dataset](https://nijianmo.github.io/amazon/index.html)
- Wu, Wu, Huang, Xie. *MIND: A Large-scale Dataset for News Recommendation.* ACL 2020. [paper](https://msnews.github.io/)

## Debiasing — popularity, selection, exposure (chapter 07)

- Chen, Dong, Wang, Feng, Zhu, Chua. *Bias and Debias in Recommender System: A Survey and Future Directions.* ACM TOIS 2022. [arXiv](https://arxiv.org/abs/2010.03240)
- Schnabel, Swaminathan, Singh, Chandak, Joachims. *Recommendations as Treatments: Debiasing Learning and Evaluation.* ICML 2016. [arXiv](https://arxiv.org/abs/1602.05352)
- Wang, Zhang, Sun, Qi. *Doubly Robust Joint Learning for Recommendation on Data Missing Not at Random.* ICML 2019. [paper](https://proceedings.mlr.press/v97/wang19n.html)
- Bonner, Vasile. *Causal Embeddings for Recommendation.* RecSys 2018. [arXiv](https://arxiv.org/abs/1706.07639)
- Wang, Liang, Charlin, Blei. *Causal Inference for Recommender Systems.* RecSys 2020. [arXiv](https://arxiv.org/abs/2007.13365)
- He, Liao, Zhang, Nie, Hu, Chua. *Neural Collaborative Filtering.* WWW 2017. [arXiv](https://arxiv.org/abs/1708.05031) (background: implicit-feedback training).
- Yang, Cui, Xu, Wang, Qi, Yu, Xiao. *Unbiased Offline Recommender Evaluation for Missing-Not-At-Random Implicit Feedback.* RecSys 2018. [arXiv](https://arxiv.org/abs/1809.03986)
- Zhang, Feng, Wang, He, Zhang, Chua. *Causal Intervention for Leveraging Popularity Bias in Recommendation.* SIGIR 2021. [arXiv](https://arxiv.org/abs/2105.06067)
- Wei, Feng, Chen, Wu, Yuan, Chua. *Model-Agnostic Counterfactual Reasoning for Eliminating Popularity Bias in Recommender System (MACR).* KDD 2021. [arXiv](https://arxiv.org/abs/2010.15363)
- Zheng, Gao, Li, Chen, Jin, Li, He, Zhou. *Disentangling Interest and Conformity for Recommendation with Causal Embedding (DICE).* WWW 2021. [arXiv](https://arxiv.org/abs/2006.11011)
- Marlin, Zemel. *Collaborative Prediction and Ranking with Non-Random Missing Data.* RecSys 2009. [paper](https://dl.acm.org/doi/10.1145/1639714.1639717)
- Yahoo! R3 Music Ratings dataset. [Site](https://webscope.sandbox.yahoo.com/)
- Coat Shopping dataset (Schnabel et al. 2016). [Site](https://www.cs.cornell.edu/~schnabts/mnar/)
- KuaiRec (also cited in mod-107 ch 09). [arXiv](https://arxiv.org/abs/2202.10842) · [Site](https://kuairec.com/)

## Privacy-preserving personalization (chapter 08)

- Dwork, McSherry, Nissim, Smith. *Calibrating Noise to Sensitivity in Private Data Analysis.* TCC 2006. [paper](https://link.springer.com/chapter/10.1007/11681878_14)
- Abadi, Chu, Goodfellow, McMahan, Mironov, Talwar, Zhang. *Deep Learning with Differential Privacy (DP-SGD).* CCS 2016. [arXiv](https://arxiv.org/abs/1607.00133)
- Mironov. *Rényi Differential Privacy.* CSF 2017. [arXiv](https://arxiv.org/abs/1702.07476)
- Bu, Dong, Long, Su. *Deep Learning with Gaussian Differential Privacy.* Harvard Data Science Review 2020. [paper](https://hdsr.mitpress.mit.edu/pub/u24wj42y/release/5)
- McMahan, Ramage, Talwar, Zhang. *Learning Differentially Private Recurrent Language Models.* ICLR 2018. [arXiv](https://arxiv.org/abs/1710.06963) (reference for DP-SGD on a model class analogous to recsys embeddings).
- Bonawitz, Ivanov, Kreuter, Marcedone, McMahan, Patel, Ramage, Segal, Seth. *Practical Secure Aggregation for Privacy-Preserving Machine Learning.* CCS 2017. [paper](https://research.google/pubs/pub45808/)
- Ippolito et al. *Training LLMs with Differential Privacy.* (various 2022 – 2024). (Bridging reference; see `ai-privacy-engineer-learning`.)
- Apple. *App Tracking Transparency.* Apple Developer. [Site](https://developer.apple.com/app-store/user-privacy-and-data-use/)
- Apple. *SKAdNetwork.* Apple Developer. [Site](https://developer.apple.com/documentation/storekit/skadnetwork)
- Google. *Privacy Sandbox: Topics, Protected Audience, Attribution Reporting.* [Site](https://privacysandbox.com/)
- Mozilla. *Total Cookie Protection.* [Blog](https://blog.mozilla.org/en/products/firefox/firefox-rolls-out-total-cookie-protection-by-default-to-all-users-worldwide/)
- WebKit. *Intelligent Tracking Prevention.* [Blog](https://webkit.org/blog/category/privacy/)
- European Parliament & Council. *Regulation (EU) 2016/679 General Data Protection Regulation (GDPR).* [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj) (Articles 22, 25, 17 are the recsys-relevant ones).
- California AG. *California Consumer Privacy Act (CCPA / CPRA).* Cal. Civ. Code § 1798.100 et seq. [Site](https://oag.ca.gov/privacy/ccpa)
- Federal Trade Commission. *Children's Online Privacy Protection Act (COPPA).* 15 USC 6501. [Site](https://www.ftc.gov/legal-library/browse/rules/childrens-online-privacy-protection-rule-coppa)

## Regulated verticals (chapter 09)

- European Parliament & Council. *Regulation (EU) 2022/2065 Digital Services Act.* [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2022/2065/oj) (Articles 14, 27, 34, 38 specifically for recsys).
- European Commission. *List of Designated Very Large Online Platforms (VLOPs) under the DSA.* [Site](https://digital-strategy.ec.europa.eu/en/policies/list-designated-vlops-and-vloses) (current designated VLOPs; updated periodically).
- European Parliament & Council. *Regulation (EU) 2024/1689 Artificial Intelligence Act.* [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) (Articles 6 – 17, Articles 71 – 72, Annex III).
- New York City Council. *Local Law 144 of 2021 on Automated Employment Decision Tools.* [Site](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page)
- NYC Department of Consumer and Worker Protection. *LL 144 Final Rule (April 2023).* [PDF](https://rules.cityofnewyork.us/wp-content/uploads/2023/04/DCWP-NOA-for-Use-of-Automated-Employment-Decisionmaking-Tools-2.pdf)
- US Congress. *Fair Credit Reporting Act (FCRA).* 15 USC § 1681 et seq. [Site](https://www.ftc.gov/legal-library/browse/statutes/fair-credit-reporting-act)
- US Congress. *Equal Credit Opportunity Act (ECOA).* 15 USC 1691. [Site](https://www.ftc.gov/legal-library/browse/statutes/equal-credit-opportunity-act)
- CFPB. *Adverse Action Notification Requirements under the ECOA and the FCRA.* Circular 2022-03. [Site](https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-under-the-equal-credit-opportunity-act/)
- Federal Reserve Board. *Supervisory Guidance on Model Risk Management (SR 11-7).* 2011. [PDF](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm)
- European Commission. *Guidelines on the implementation of DSA Article 27.* (Various; check current Commission guidance.)
- Colorado General Assembly. *Colorado AI Act (SB 24-205).* 2024. [Site](https://leg.colorado.gov/bills/sb24-205) (US state-level AI legislation; applicability varies).

## Boundaries to peer tracks (chapter 10)

- *This chapter is a boundary document and composes references used throughout.* The peer tracks own the deep references:
  - NIST. *AI Risk Management Framework (AI RMF 1.0).* 2023. [Site](https://www.nist.gov/itl/ai-risk-management-framework) · [PDF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) (owned by `ai-risk-engineer-learning`).
  - ISO/IEC 42001:2023 *AI management system standard.* [Site](https://www.iso.org/standard/81230.html) (owned by `ai-risk-engineer-learning`).
  - Mitchell, Wu, Zaldivar, Barnes, Vasserman, Hutchinson, Spitzer, Raji, Gebru. *Model Cards for Model Reporting.* FAT* 2019. [arXiv](https://arxiv.org/abs/1810.03993) (owned by `ai-risk-engineer-learning`).
  - Dwork, Roth. *The Algorithmic Foundations of Differential Privacy.* FnT TCS 2014. [paper](https://www.cis.upenn.edu/~aaroth/privacybook.html) (owned by `ai-privacy-engineer-learning`).

## Datasets

- MovieLens-1M and MovieLens-20M. [Site](https://grouplens.org/datasets/movielens/)
- Amazon Reviews (McAuley / UCSD). [Site](https://nijianmo.github.io/amazon/index.html)
- Yahoo! R3 Music Ratings (MCAR test slice). [Site](https://webscope.sandbox.yahoo.com/)
- Coat Shopping (Schnabel et al. 2016). [Site](https://www.cs.cornell.edu/~schnabts/mnar/)
- KuaiRec (fully-observed Kuaishou slice). [Site](https://kuairec.com/)
- KuaiRand (Kuaishou explicit exposure randomisation). [Site](https://kuairand.com/)
- MIND (Microsoft News). [Site](https://msnews.github.io/)
- Last.fm 360K / 1K (music with tags). [Site](http://ocelma.net/MusicRecommendationDataset/index.html)
- UCI Adult (classifier-fairness benchmark, re-shapeable for audit scenarios). [Site](https://archive.ics.uci.edu/dataset/2/adult)
- US Census Surnames files (for BISG). [Site](https://www.census.gov/topics/population/genealogy/data/2010_surnames.html)

## Libraries and tooling

- LightFM. [Repo](https://github.com/lyst/lightfm) · [Docs](https://making.lyst.com/lightfm/)
- `implicit` (fast CF). [Repo](https://github.com/benfred/implicit)
- `sentence-transformers`. [Repo](https://github.com/UKPLab/sentence-transformers) · [Docs](https://www.sbert.net/)
- Opacus (DP-SGD for PyTorch). [Repo](https://github.com/pytorch/opacus) · [Docs](https://opacus.ai/)
- TensorFlow Privacy. [Repo](https://github.com/tensorflow/privacy)
- Flower (federated learning). [Repo](https://github.com/adap/flower)
- TensorFlow Federated. [Repo](https://github.com/tensorflow/federated)
- AI Fairness 360 (IBM; metrics + mitigations). [Repo](https://github.com/Trusted-AI/AIF360)
- Fairlearn (Microsoft; metrics + mitigations). [Repo](https://github.com/fairlearn/fairlearn) · [Docs](https://fairlearn.org/)
- `surgeo` (BISG in Python). [Repo](https://github.com/theonaunheim/surgeo)
- scikit-learn (TF-IDF, baseline models). [Repo](https://github.com/scikit-learn/scikit-learn)
- Open Bandit Pipeline (OPE for off-policy eval; also in mod-107). [Repo](https://github.com/st-tech/zr-obp)

## Industry engineering posts (context)

- Netflix Research. *Interpretable Model-Agnostic Explanations.* [Site](https://research.netflix.com/) (various posts on responsible-recsys topics; search for "fairness" and "calibration").
- Pinterest Engineering. *Inclusive AI: Research toward More Inclusive Recommendations.* [Medium](https://medium.com/pinterest-engineering) (several posts; see "Diverse Representations").
- Spotify Research. *Fairness in Music Recommendations.* [Site](https://research.atspotify.com/)
- LinkedIn Engineering. *Fair representation and skill-gap analysis in Talent Recommendations.* [Blog](https://engineering.linkedin.com/blog) (several posts on fair-matching in employment search).
- Meta AI. *Casual Conversations v2 (bias in representation).* [Research](https://ai.meta.com/research/) (search for "fairness").
- Google Research. *Responsible AI Principles & Fairness research.* [Site](https://research.google/pubs/?category=machine-intelligence&responsible-ai) (fairness publications, including the trust-bias and group-fairness papers).
- Microsoft Fairlearn posts. [Fairlearn docs](https://fairlearn.org/) (grounded in production experience).
