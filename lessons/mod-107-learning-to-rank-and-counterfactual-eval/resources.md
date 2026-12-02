# Resources for mod-107-learning-to-rank-and-counterfactual-eval

Primary references cited by the chapters. Links go to the original paper, dataset, library documentation, or engineering-blog source wherever possible.

## The LTR contract and where pointwise breaks (chapter 01)

- *This chapter is a framing / taxonomy document and composes references used in chapters 02 – 11.* It names the boundary to:
  - `model-evaluation-engineer-learning` (peer track, level 30) for methodology-of-methodology depth.
  - mod-105 of this track (DLRM pattern-template) for the pointwise ranker baseline.
  - mod-108 of this track (bandits / exploration) for the data-collection policy that generates propensity-structured logs.
  - mod-110 of this track (online experimentation) for the A/B test the launch gate filters into.
- Chapelle, Zhang. *A Dynamic Bayesian Network Click Model for Web Search Ranking.* WWW 2009. [arXiv](https://arxiv.org/abs/0905.2814) (cited as background for the counterfactual-turn preview; built on in chapter 05).
- Chapelle, Metlzer, Zhang, Grinspan. *Expected Reciprocal Rank for Graded Relevance.* CIKM 2009. [ACM](https://dl.acm.org/doi/10.1145/1645953.1646033)

## RankNet, LambdaRank, LambdaMART, and ListNet (chapter 02)

- Burges, Shaked, Renshaw, Lazier, Deeds, Hamilton, Hullender. *Learning to Rank using Gradient Descent (RankNet).* ICML 2005. [paper](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)
- Burges, Ragno, Le. *Learning to Rank with Nonsmooth Cost Functions (LambdaRank).* NIPS 2006. [paper](https://proceedings.neurips.cc/paper_files/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html)
- Burges. *From RankNet to LambdaRank to LambdaMART: An Overview.* Microsoft Research Technical Report MSR-TR-2010-82, 2010. [paper](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)
- Cao, Qin, Liu, Tsai, Li. *Learning to Rank: From Pairwise Approach to Listwise Approach (ListNet).* ICML 2007. [paper](https://www.microsoft.com/en-us/research/publication/learning-to-rank-from-pairwise-approach-to-listwise-approach/)
- Donmez, Svore, Burges. *On the Local Optimality of LambdaRank.* SIGIR 2009. [paper](https://dl.acm.org/doi/10.1145/1571941.1571989)
- Friedman. *Greedy Function Approximation: A Gradient Boosting Machine (MART).* Annals of Statistics, 2001. [paper](https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full)
- Bruch, Han, Bendersky, Najork. *A Stochastic Treatment of Learning to Rank Scoring Functions.* WSDM 2020. [arXiv](https://arxiv.org/abs/2003.01896)

## LightGBM `lambdarank` and XGBoost `rank:ndcg` (chapter 03)

- Ke, Meng, Finley, Wang, Chen, Ma, Ye, Liu. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017. [paper](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [Repo](https://github.com/microsoft/LightGBM) · [Docs](https://lightgbm.readthedocs.io/)
- Chen, Guestrin. *XGBoost: A Scalable Tree Boosting System.* KDD 2016. [arXiv](https://arxiv.org/abs/1603.02754) · [Repo](https://github.com/dmlc/xgboost) · [Docs](https://xgboost.readthedocs.io/)
- Microsoft Learning to Rank Datasets (MSLR-WEB10K, MSLR-WEB30K). [Site](https://www.microsoft.com/en-us/research/project/mslr/)
- Chapelle, Chang. *Yahoo! Learning to Rank Challenge Overview.* JMLR Workshop and Conference Proceedings, 2011. [paper](http://proceedings.mlr.press/v14/chapelle11a.html)
- Dato, Lucchese, Nardini, Orlando, Perego, Tonellotto, Venturini. *Fast Ranking with Additive Ensembles of Oblivious and Non-Oblivious Regression Trees.* ACM TOIS 2016 / Istella LETOR dataset. [Site](http://quickrank.isti.cnr.it/istella-dataset/)

## TF-Ranking — neural LTR and the GBDT-vs-neural ablation (chapter 04)

- Pasumarthi, Bruch, Wang, Li, Bendersky, Najork, Wolf, Anil, Lu, Zhuang, Wu, Mettu, Goldberg, Sun, Hung, Deng, Park, Zhang, Wang, Wu, Deng, Aiello, Vo, Nguyen, Choi, Metzler, Bing, Golgher. *TF-Ranking: Scalable TensorFlow Library for Learning-to-Rank.* KDD 2019. [arXiv](https://arxiv.org/abs/1812.00073) · [Repo](https://github.com/tensorflow/ranking) · [Docs](https://www.tensorflow.org/ranking)
- Wang, Li, Golbandi, Bendersky, Najork. *The LambdaLoss Framework for Ranking Metric Optimization.* CIKM 2018. [paper](https://research.google/pubs/pub47258/)
- Qin, Yan, Zhuang, Wang, Bendersky, Najork. *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees? (DASALC)* ICLR 2021. [paper](https://openreview.net/forum?id=Ut1vF_q_vC)
- Qin, Liu, Li. *A General Approximation Framework for Direct Optimization of Information Retrieval Measures (ApproxNDCG).* Information Retrieval, 2010. [paper](https://link.springer.com/article/10.1007/s10791-009-9124-x)
- Ai, Bi, Guo, Croft. *Learning a Deep Listwise Context Model for Ranking Refinement (DLCM).* SIGIR 2018. [arXiv](https://arxiv.org/abs/1804.05936)
- Pang, Xu, Ai, Lan, Guo, Cheng. *SetRank: Learning a Permutation-Invariant Ranking Model for Information Retrieval.* SIGIR 2020. [arXiv](https://arxiv.org/abs/1912.05891)
- Ai, Wang, Golbandi, Bendersky, Najork. *Learning Groupwise Multivariate Scoring Functions Using Deep Neural Networks.* ICTIR 2019. [arXiv](https://arxiv.org/abs/1811.04415)
- Lee, Lee, Kim, Kang, Kim. *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks.* ICML 2019. [arXiv](https://arxiv.org/abs/1810.00825)

## Position bias — PBM, cascade, trust-bias click models (chapter 05)

- Craswell, Zoeter, Taylor, Ramsey. *An Experimental Comparison of Click Position-Bias Models (Cascade).* WSDM 2008. [paper](https://www.microsoft.com/en-us/research/publication/an-experimental-comparison-of-click-position-bias-models/)
- Chapelle, Zhang. *A Dynamic Bayesian Network Click Model for Web Search Ranking (DBN).* WWW 2009. [arXiv](https://arxiv.org/abs/0905.2814)
- Dupret, Piwowarski. *A User Browsing Model to Predict Search Engine Click Data from Past Observations (UBM).* SIGIR 2008. [paper](https://dl.acm.org/doi/10.1145/1390334.1390392)
- Joachims, Granka, Pan, Hembrooke, Gay. *Accurately Interpreting Clickthrough Data as Implicit Feedback.* SIGIR 2005. [paper](https://www.cs.cornell.edu/people/tj/publications/joachims_etal_05a.pdf)
- Joachims, Granka, Pan, Hembrooke, Radlinski, Gay. *Evaluating the Accuracy of Implicit Feedback from Clicks and Query Reformulations in Web Search.* ACM TOIS 2007. [paper](https://www.cs.cornell.edu/people/tj/publications/joachims_etal_07a.pdf)
- Agarwal, Wang, Li, Dupret, Grossman, Najork. *Addressing Trust Bias for Unbiased Learning-to-Rank.* WWW 2019. [paper](https://research.google/pubs/pub47859/)
- Chuklin, Markov, de Rijke. *Click Models for Web Search.* Morgan & Claypool, 2015. [book](https://www.morganclaypool.com/doi/10.2200/S00654ED1V01Y201507ICR043)
- Chapelle, Metlzer, Zhang, Grinspan. *Expected Reciprocal Rank for Graded Relevance (ERR).* CIKM 2009. [ACM](https://dl.acm.org/doi/10.1145/1645953.1646033)

## Propensity estimation — randomised-swap and online-logged (chapter 06)

- Wang, Bendersky, Metzler, Najork. *Learning to Rank with Selection Bias in Personal Search.* SIGIR 2016. [paper](https://research.google/pubs/pub45286/)
- Wang, Golbandi, Bendersky, Metlzer, Najork. *Position Bias Estimation for Unbiased Learning to Rank in Personal Search.* WSDM 2018. [paper](https://research.google/pubs/pub46485/)
- Fang, Agarwal, Bendersky. *Intervention Harvesting for Context-Dependent Examination-Bias Estimation.* SIGIR 2019. [arXiv](https://arxiv.org/abs/1811.01802)
- Agarwal, Takatsu, Zaitsev, Joachims. *A General Framework for Counterfactual Learning-to-Rank.* SIGIR 2019. [arXiv](https://arxiv.org/abs/1805.00065)
- Fox, Karnawat, Mydland, Dumais, White. *Evaluating implicit measures to improve the search experience.* ACM TOIS 2005. [paper](https://dl.acm.org/doi/10.1145/1055709.1055714)

## IPS-LTR and Recommendations-as-Treatments (chapter 07)

- Joachims, Swaminathan, Schnabel. *Unbiased Learning-to-Rank with Biased Feedback.* WSDM 2017 (Best Paper). [arXiv](https://arxiv.org/abs/1608.04468)
- Schnabel, Swaminathan, Singh, Chandak, Joachims. *Recommendations as Treatments: Debiasing Learning and Evaluation.* ICML 2016. [arXiv](https://arxiv.org/abs/1602.05352)
- Agarwal, Takatsu, Zaitsev, Joachims. *A General Framework for Counterfactual Learning-to-Rank.* SIGIR 2019. [arXiv](https://arxiv.org/abs/1805.00065)
- Rosenbaum, Rubin. *The Central Role of the Propensity Score in Observational Studies for Causal Effects.* Biometrika, 1983. [paper](https://academic.oup.com/biomet/article-abstract/70/1/41/240879)
- Robins, Rotnitzky, Zhao. *Estimation of Regression Coefficients When Some Regressors Are Not Always Observed.* JASA, 1994. [paper](https://www.tandfonline.com/doi/abs/10.1080/01621459.1994.10476818)
- Oosterhuis, de Rijke. *Policy-Aware Unbiased Learning to Rank for Top-k Rankings.* SIGIR 2020. [arXiv](https://arxiv.org/abs/2005.09035)

## Off-policy evaluation — IPS, SNIPS, DR, POEM (chapter 08)

- Swaminathan, Joachims. *The Self-Normalized Estimator for Counterfactual Learning (SNIPS).* NeurIPS 2015. [paper](https://papers.nips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html)
- Dudík, Langford, Li. *Doubly Robust Policy Evaluation and Learning.* ICML 2011. [arXiv](https://arxiv.org/abs/1103.4601)
- Swaminathan, Joachims. *Counterfactual Risk Minimization: Learning from Logged Bandit Feedback (POEM).* ICML 2015. [arXiv](https://arxiv.org/abs/1502.02362)
- Joachims, Swaminathan, de Rijke. *Deep Learning with Logged Bandit Feedback (BanditNet).* ICLR 2018. [arXiv](https://arxiv.org/abs/1805.07043)
- Wang, Agarwal, Dudík. *Optimal and Adaptive Off-Policy Evaluation in Contextual Bandits (SWITCH).* ICML 2017. [arXiv](https://arxiv.org/abs/1612.01205)
- Swaminathan, Krishnamurthy, Agarwal, Dudík, Langford, Jose, Zitouni. *Off-Policy Evaluation for Slate Recommendation (PseudoInverse).* NeurIPS 2017. [arXiv](https://arxiv.org/abs/1605.04812)
- Saito, Aihara, Matsutani, Narita. *Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation.* NeurIPS 2021 Datasets & Benchmarks. [arXiv](https://arxiv.org/abs/2008.07146) · [Repo](https://github.com/st-tech/zr-obp)
- Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, Robins. *Double/Debiased Machine Learning for Treatment and Structural Parameters.* ECTA 2018. [paper](https://arxiv.org/abs/1608.00060)
- Hahn. *On the Role of the Propensity Score in Efficient Semiparametric Estimation of Average Treatment Effects.* ECTA 1998. [paper](https://www.jstor.org/stable/2998560)
- Rubin. *Estimating Causal Effects of Treatments in Randomized and Nonrandomized Studies.* J. Educational Psychology, 1974. [paper](https://psycnet.apa.org/record/1975-06502-001)

## KuaiRec — a fully-observed benchmark (chapter 09)

- Gao, Li, Xia, Wang, Pan, Chen. *KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems.* CIKM 2022. [arXiv](https://arxiv.org/abs/2202.10842) · [Site](https://kuairec.com/) · [Repo](https://github.com/chongminggao/KuaiRec)
- Gao, Li, He, Ma, Wang, Lian, Chen. *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos.* CIKM 2022. [arXiv](https://arxiv.org/abs/2208.08696) · [Site](https://kuairand.com/) (sibling dataset with explicit exposure randomisation)
- Marlin, Zemel, Roweis, Slaney. *Collaborative Filtering and the Missing at Random Assumption.* UAI 2007. [arXiv](https://arxiv.org/abs/1206.5267)
- Yahoo! R3 Music Ratings dataset. [Site](https://webscope.sandbox.yahoo.com/) (small MCAR test slice; used in Schnabel et al. ICML 2016)
- Coat Shopping dataset (Schnabel et al. ICML 2016). [Site](https://www.cs.cornell.edu/~schnabts/mnar/)
- Saito, Aihara, Matsutani, Narita. *Open Bandit Dataset.* (above) — ZOZOTOWN fashion-retail logs with real logging-policy probabilities; the modern complement to KuaiRec for OPE validation when fully-observed data is not available.

## The pre-A/B offline launch gate (chapter 10)

- *This chapter is a release-checklist / operational-practices document and composes chapters 05 – 09.* It does not introduce new primary references.
- Deng, Xu, Kohavi, Walker. *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED).* WSDM 2013. [paper](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf) (referenced for variance-reduction techniques feeding the gate's bootstrap CI logic)
- Kohavi, Tang, Xu. *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing.* Cambridge University Press, 2020. [book](https://experimentguide.com/) (the reference for A/B discipline that composes with the offline gate)
- Open Bandit Pipeline (OBP) above — the reference OPE library the gate's SNIPS / DR implementations should match.

## Boundary to `model-evaluation-engineer-learning` (chapter 11)

- *This chapter is a boundary / scope document and composes references used throughout.* Methodology-of-methodology depth lives at the peer track; see that track's resources for:
  - Debiased / double ML (Chernozhukov et al. ECTA 2018, above).
  - Semi-parametric efficiency bounds (Hahn 1998, above; Van der Vaart *Asymptotic Statistics* Cambridge, 2000).
  - Causal discovery.
  - Sequential testing / multi-armed stopping rules.
  - Advanced experimental design.

## Datasets

- Microsoft Learning to Rank Datasets (MSLR-WEB10K, MSLR-WEB30K). [Site](https://www.microsoft.com/en-us/research/project/mslr/)
- Yahoo! Learning to Rank Challenge Set 1 and Set 2. [Site](https://webscope.sandbox.yahoo.com/) — academic access.
- Istella LETOR. [Site](http://quickrank.isti.cnr.it/istella-dataset/)
- KuaiRec (Kuaishou fully-observed). [Site](https://kuairec.com/)
- KuaiRand (Kuaishou explicit exposure randomisation). [Site](https://kuairand.com/)
- Yahoo! R3 Music Ratings (MCAR test slice). [Site](https://webscope.sandbox.yahoo.com/)
- Coat Shopping (Schnabel et al. 2016). [Site](https://www.cs.cornell.edu/~schnabts/mnar/)
- Open Bandit Dataset (ZOZOTOWN, known propensities). [Site](https://research.zozo.com/data.html)
- LETOR 4.0 (classical IR benchmark). [Site](https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/)

## Libraries and tooling

- LightGBM. [Repo](https://github.com/microsoft/LightGBM) · [Docs](https://lightgbm.readthedocs.io/)
- XGBoost. [Repo](https://github.com/dmlc/xgboost) · [Docs](https://xgboost.readthedocs.io/)
- TF-Ranking. [Repo](https://github.com/tensorflow/ranking) · [Docs](https://www.tensorflow.org/ranking)
- Open Bandit Pipeline (OBP). [Repo](https://github.com/st-tech/zr-obp)
- RecBole. [Repo](https://github.com/RUCAIBox/RecBole) · [Docs](https://recbole.io/) (ships several unbiased-LTR baselines)
- allRank (NeuralNDCG, listwise losses). [Repo](https://github.com/allegro/allRank)
- PyTerrier (IR research pipelines). [Repo](https://github.com/terrier-org/pyterrier)

## Industry engineering posts (context)

- Netflix Technology Blog. [Medium](https://netflixtechblog.com/) (various posts on offline-online reconciliation and A/B practice)
- Pinterest Engineering. [Medium](https://medium.com/pinterest-engineering) (several posts on ranking + exploration)
- LinkedIn Engineering. [Blog](https://engineering.linkedin.com/blog) (feed ranking and A/B testing practice)
- Microsoft Experimentation Platform. [Site](https://exp-platform.com/) (CUPED, A/B methodology)
- Airbnb Engineering. [Blog](https://medium.com/airbnb-engineering) (ranking and experimentation)
- Yelp Engineering. [Blog](https://engineeringblog.yelp.com/) (search ranking posts)
