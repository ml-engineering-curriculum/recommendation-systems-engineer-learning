# Resources for mod-108-bandits-rl-and-exploration

Primary references cited by the chapters. Links go to the original paper, dataset, library documentation, or engineering-blog source wherever possible.

## The exploration contract and where supervised breaks (chapter 01)

- *This chapter is a framing / taxonomy document and composes references used in chapters 02 – 10.* It names the boundaries to:
  - `model-evaluation-engineer-learning` (peer track, level 30) for methodology-of-methodology on OPE estimators.
  - `ai-risk-engineer-learning` (peer track, level 25) for adversarial-ML on exploration abuse.
  - mod-107 of this track (counterfactual evaluation) for the IPS / SNIPS / DR machinery exploration composes with.
  - mod-110 of this track (online experimentation) for the A/B + CUPED discipline the exploration standard integrates into.
- Robbins. *Some Aspects of the Sequential Design of Experiments.* Bulletin of the AMS, 1952. [paper](https://projecteuclid.org/euclid.bams/1183517370)
- Sutton, Barto. *Reinforcement Learning: An Introduction.* 2nd ed., MIT Press, 2018. [book](http://incompleteideas.net/book/the-book-2nd.html)

## Multi-armed bandit baselines — ε-greedy, UCB, Thompson (chapter 02)

- Lai, Robbins. *Asymptotically Efficient Adaptive Allocation Rules.* Advances in Applied Mathematics, 1985. [paper](https://www.sciencedirect.com/science/article/pii/0196885885900028)
- Auer, Cesa-Bianchi, Fischer. *Finite-time Analysis of the Multiarmed Bandit Problem (UCB1).* Machine Learning, 2002. [paper](https://link.springer.com/article/10.1023/A:1013689704352)
- Audibert, Munos, Szepesvári. *Exploration-Exploitation Tradeoff Using Variance Estimates in Multi-armed Bandits (UCB-V).* Theoretical Computer Science, 2009. [paper](https://www.sciencedirect.com/science/article/pii/S030439750900067X)
- Garivier, Cappé. *The KL-UCB Algorithm for Bounded Stochastic Bandits and Beyond.* COLT 2011. [arXiv](https://arxiv.org/abs/1102.2490)
- Thompson. *On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples.* Biometrika, 1933. [paper](https://academic.oup.com/biomet/article-abstract/25/3-4/285/200862)
- Chapelle, Li. *An Empirical Evaluation of Thompson Sampling.* NIPS 2011. [paper](https://papers.nips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html)
- Agrawal, Goyal. *Analysis of Thompson Sampling for the Multi-armed Bandit Problem.* COLT 2012. [arXiv](https://arxiv.org/abs/1111.1797)
- Agrawal, Goyal. *Further Optimal Regret Bounds for Thompson Sampling.* AISTATS 2013. [arXiv](https://arxiv.org/abs/1209.3353)
- Russo, Van Roy. *Learning to Optimize via Posterior Sampling.* Mathematics of Operations Research, 2014. [arXiv](https://arxiv.org/abs/1301.2609)
- Garivier, Moulines. *On Upper-Confidence Bound Policies for Non-Stationary Bandit Problems.* ALT 2011. [arXiv](https://arxiv.org/abs/0805.3415)
- Slivkins. *Introduction to Multi-Armed Bandits.* Foundations and Trends in Machine Learning, 2019. [arXiv](https://arxiv.org/abs/1904.07272) · [book site](https://banditalgs.com/)
- Lattimore, Szepesvári. *Bandit Algorithms.* Cambridge University Press, 2020. [book](https://tor-lattimore.com/downloads/book/book.pdf)

## LinUCB and the contextual bandit (chapter 03)

- Li, Chu, Langford, Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation (LinUCB).* WWW 2010. [arXiv](https://arxiv.org/abs/1003.0146)
- Li, Chu, Langford, Wang. *Unbiased Offline Evaluation of Contextual-Bandit-Based News Article Recommendation Algorithms.* WSDM 2011. [arXiv](https://arxiv.org/abs/1003.5956)
- Agrawal, Goyal. *Thompson Sampling for Contextual Bandits with Linear Payoffs.* ICML 2013. [arXiv](https://arxiv.org/abs/1209.3352)
- Chu, Li, Reyzin, Schapire. *Contextual Bandits with Linear Payoff Functions.* AISTATS 2011. [paper](http://proceedings.mlr.press/v15/chu11a/chu11a.pdf)
- Abbasi-Yadkori, Pál, Szepesvári. *Improved Algorithms for Linear Stochastic Bandits.* NIPS 2011. [paper](https://papers.nips.cc/paper/2011/hash/e1d5be1c7f2f456670de3d53c7b54f4a-Abstract.html)
- Srinivas, Krause, Kakade, Seeger. *Gaussian Process Optimization in the Bandit Setting: No Regret and Experimental Design (GP-UCB).* ICML 2010. [arXiv](https://arxiv.org/abs/0912.3995)

## Vowpal Wabbit contextual bandit — logging and replay (chapter 04)

- Vowpal Wabbit. [Repo](https://github.com/VowpalWabbit/vowpal_wabbit) · [Docs](https://vowpalwabbit.org/) · [Contextual Bandit Tutorial](https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/cb_simulation.html)
- Langford, Zhang. *The Epoch-Greedy Algorithm for Contextual Multi-armed Bandits.* NIPS 2007. [paper](https://papers.nips.cc/paper/2007/hash/4b04a686b0ad13dce35fa99fa4161c65-Abstract.html)
- Dudík, Langford, Li. *Doubly Robust Policy Evaluation and Learning.* ICML 2011. [arXiv](https://arxiv.org/abs/1103.4601) (also cited in mod-107 ch. 08)
- Swaminathan, Joachims. *The Self-Normalized Estimator for Counterfactual Learning (SNIPS).* NeurIPS 2015. [paper](https://papers.nips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html)
- Beygelzimer, Langford. *The Offset Tree for Learning with Partial Labels.* KDD 2009. [arXiv](https://arxiv.org/abs/0812.4044)
- Bietti, Agarwal, Langford. *A Contextual Bandit Bake-off.* JMLR 2021 / arXiv 2018. [arXiv](https://arxiv.org/abs/1802.04064) — the comprehensive evaluation of VW's CB variants.
- Microsoft Personalizer (Azure Cognitive Services; VW-based CB product). [Docs](https://learn.microsoft.com/en-us/azure/cognitive-services/personalizer/)

## ILOVETOCONBANDITS and the Decision Service architecture (chapter 05)

- Agarwal, Hsu, Kale, Langford, Li, Schapire. *Taming the Monster: A Fast and Simple Algorithm for Contextual Bandits (ILOVETOCONBANDITS).* ICML 2014. [arXiv](https://arxiv.org/abs/1402.0555)
- Agarwal, Bird, Cozowicz, Hoang, Langford, Lee, Li, Melamed, Oshri, Ribas, Sen, Slivkins. *A Multiworld Testing Decision Service.* NSDI 2016. [arXiv](https://arxiv.org/abs/1606.03966)
- Beygelzimer, Langford, Li, Reyzin, Schapire. *Contextual Bandit Algorithms with Supervised Learning Guarantees (EXP4-P).* AISTATS 2011. [arXiv](https://arxiv.org/abs/1002.4058)
- Dudík, Hsu, Kale, Karampatziakis, Langford, Reyzin, Zhang. *Efficient Optimal Learning for Contextual Bandits.* UAI 2011. [arXiv](https://arxiv.org/abs/1106.2369)
- Microsoft Research — Decision Service (now Azure Personalizer). [Project page](https://www.microsoft.com/en-us/research/project/decision-service/)

## Slate-RL with SlateQ (chapter 06)

- Ie, Jain, Narvekar, Agarwal, Wu, Chen, Boutilier. *SlateQ: A Tractable Decomposition for Reinforcement Learning with Recommendation Sets.* IJCAI 2019. [arXiv](https://arxiv.org/abs/1905.12767)
- Ie, Hsu, Mladenov, Jain, Narvekar, Wang, Wu, Boutilier. *RecSim: A Configurable Simulation Platform for Recommender Systems.* arXiv 2019. [arXiv](https://arxiv.org/abs/1909.04847) · [Repo](https://github.com/google-research/recsim) · [RecSim-NG Repo](https://github.com/google-research/recsim_ng)
- Jiang, Krishnamurthy, Agarwal. *Reinforcement Learning with Combinatorial Actions: An Application to Vehicle Routing.* NeurIPS 2019. [arXiv](https://arxiv.org/abs/1912.01180)
- Mnih, Kavukcuoglu, Silver, et al. *Human-Level Control through Deep Reinforcement Learning (DQN).* Nature 2015. [paper](https://www.nature.com/articles/nature14236)
- Van Hasselt, Guez, Silver. *Deep Reinforcement Learning with Double Q-learning (Double DQN).* AAAI 2016. [arXiv](https://arxiv.org/abs/1509.06461)
- Wang, Schaul, Hessel, van Hasselt, Lanctot, de Freitas. *Dueling Network Architectures for Deep Reinforcement Learning.* ICML 2016. [arXiv](https://arxiv.org/abs/1511.06581)
- McFadden. *Conditional Logit Analysis of Qualitative Choice Behavior.* Frontiers in Econometrics, 1974. [paper](https://eml.berkeley.edu/reprints/mcfadden/zarembka.pdf) — the choice-model machinery SlateQ uses.

## Top-K Off-Policy REINFORCE (chapter 07)

- Chen, Beutel, Covington, Jain, Belletti, Chi. *Top-K Off-Policy Correction for a REINFORCE Recommender System.* WSDM 2019. [arXiv](https://arxiv.org/abs/1812.02353)
- Williams. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning (REINFORCE).* Machine Learning, 1992. [paper](https://link.springer.com/article/10.1007/BF00992696)
- Swaminathan, Joachims. *Counterfactual Risk Minimization: Learning from Logged Bandit Feedback (POEM).* ICML 2015. [arXiv](https://arxiv.org/abs/1502.02362) (also cited in mod-107 ch. 08)
- Schulman, Moritz, Levine, Jordan, Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation (GAE).* ICLR 2016. [arXiv](https://arxiv.org/abs/1506.02438)
- Schulman, Wolski, Dhariwal, Radford, Klimov. *Proximal Policy Optimization Algorithms (PPO).* arXiv 2017. [arXiv](https://arxiv.org/abs/1707.06347)
- Joachims, Swaminathan, de Rijke. *Deep Learning with Logged Bandit Feedback (BanditNet).* ICLR 2018. [arXiv](https://arxiv.org/abs/1805.07043)
- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016. [paper](https://dl.acm.org/doi/10.1145/2959100.2959190) (context for the YouTube deployment the paper improves on)

## Applied RL with ReAgent / Horizon (chapter 08)

- Gauci, Conti, Liang, Virochsiri, He, Kaden, Narayanan, Ye, Chen, Fujimoto. *Horizon: Facebook's Open Source Applied Reinforcement Learning Platform.* arXiv 2018. [arXiv](https://arxiv.org/abs/1811.00260) · [Repo](https://github.com/facebookresearch/ReAgent)
- Fujimoto, Meger, Precup. *Off-Policy Deep Reinforcement Learning without Exploration (Batch Constrained Q-learning / BCQ).* ICML 2019. [arXiv](https://arxiv.org/abs/1812.02900)
- Lillicrap, Hunt, Pritzel, Heess, Erez, Tassa, Silver, Wierstra. *Continuous Control with Deep Reinforcement Learning (DDPG).* ICLR 2016. [arXiv](https://arxiv.org/abs/1509.02971)
- Haarnoja, Zhou, Abbeel, Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor (SAC).* ICML 2018. [arXiv](https://arxiv.org/abs/1801.01290)
- Hessel, Modayil, van Hasselt, Schaul, Ostrovski, Dabney, Horgan, Piot, Azar, Silver. *Rainbow: Combining Improvements in Deep Reinforcement Learning.* AAAI 2018. [arXiv](https://arxiv.org/abs/1710.02298)
- Jaques, Ghandeharioun, Shen, Ferguson, Lapedriza, Jones, Gu, Picard. *Human-Centric Dialog Training via Offline Reinforcement Learning.* EMNLP 2020. [arXiv](https://arxiv.org/abs/2010.05848) — applied-RL recipe generalisation.
- Precup, Sutton, Singh. *Eligibility Traces for Off-Policy Policy Evaluation.* ICML 2000. [paper](https://scholarworks.umass.edu/cgi/viewcontent.cgi?article=1079&context=cs_faculty_pubs) — the foundation for Sequential DR in Horizon's CPE.
- Jiang, Li. *Doubly Robust Off-Policy Value Evaluation for Reinforcement Learning.* ICML 2016. [arXiv](https://arxiv.org/abs/1511.03722) — the sequential DR estimator used by applied-RL OPE pipelines.
- Thomas, Brunskill. *Data-Efficient Off-Policy Policy Evaluation for Reinforcement Learning.* ICML 2016. [arXiv](https://arxiv.org/abs/1604.00923)

## The exploration-exploitation standard (chapter 09)

- *This chapter is an operational-practices / release-checklist document and composes chapters 02 – 08.* It does not introduce new primary references of its own.
- Deng, Xu, Kohavi, Walker. *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED).* WSDM 2013. [paper](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf) — the A/B variance-reduction technique the standard integrates with.
- Kohavi, Tang, Xu. *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing.* Cambridge University Press, 2020. [book](https://experimentguide.com/)
- Agarwal, Bird, et al. NSDI 2016 (above) — the Decision Service paper names much of the operational practice this chapter codifies.

## Boundary to `ai-risk-engineer-learning` (chapter 10)

- Christakopoulou, Banerjee. *Adversarial Recommendation: Attack of the Learned Fake Users.* RecSys 2019. [arXiv](https://arxiv.org/abs/1809.08336)
- Jia, Liu, Gong. *Data Poisoning Attacks on Factorization-Based Collaborative Filtering.* NeurIPS 2016. [arXiv](https://arxiv.org/abs/1608.08182)
- Li, Wang, Tang, Liu. *Data Poisoning Attacks on Cross-Domain Recommendation.* CIKM 2020. [arXiv](https://arxiv.org/abs/2007.02164)
- Yang, Guo, Cai, Han, Dong, Liu, Wang, Feng. *Adversarial Attacks and Defenses in Deep Learning: From a Perspective of Cybersecurity.* ACM Computing Surveys, 2023. [paper](https://dl.acm.org/doi/10.1145/3547330) — background.
- Goodfellow, Shlens, Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR 2015. [arXiv](https://arxiv.org/abs/1412.6572) — background.
- *This chapter is a boundary / scope document and composes references used throughout.* The adversarial-ML literature proper is owned by the `ai-risk-engineer-learning` peer track; see that track's resources for the full set.

## Simulators and datasets

- RecSim / RecSim-NG (Google Research, configurable recsys simulators). [RecSim Repo](https://github.com/google-research/recsim) · [RecSim-NG Repo](https://github.com/google-research/recsim_ng)
- Open Bandit Dataset (ZOZOTOWN fashion-retail logs with explicit propensities). [Site](https://research.zozo.com/data.html) · [Paper](https://arxiv.org/abs/2008.07146)
- Open Bandit Pipeline (OBP — reference implementations of IPS / SNIPS / DR / Switch-DR). [Repo](https://github.com/st-tech/zr-obp) · [Docs](https://zr-obp.readthedocs.io/)
- MovieLens / Million Song Dataset (classical recsys benchmarks; can be adapted as a bandit testbed by treating ratings as rewards and the production policy as a logging policy). [MovieLens](https://grouplens.org/datasets/movielens/) · [MSD](http://millionsongdataset.com/)
- KuaiRec (fully-observed matrix; usable for OPE validation). [Site](https://kuairec.com/) (also cited in mod-107 ch. 09)
- Criteo Display Advertising Challenge (large-scale click logs; often used as a bandit benchmark). [Site](https://www.kaggle.com/c/criteo-display-ad-challenge)

## Libraries and tooling

- Vowpal Wabbit. [Repo](https://github.com/VowpalWabbit/vowpal_wabbit) · [Docs](https://vowpalwabbit.org/)
- ReAgent (Meta applied-RL platform; formerly Horizon). [Repo](https://github.com/facebookresearch/ReAgent) · [Docs](https://reagent.ai/)
- RLlib (Ray-based scalable RL). [Docs](https://docs.ray.io/en/latest/rllib/index.html) · [Repo](https://github.com/ray-project/ray/tree/master/rllib)
- Stable-Baselines3 (PyTorch RL baselines, convenient for prototyping). [Repo](https://github.com/DLR-RM/stable-baselines3)
- Tianshou (PyTorch deep RL library). [Repo](https://github.com/thu-ml/tianshou)
- Open Bandit Pipeline (OBP — IPS / SNIPS / DR / Slate-aware OPE estimators). [Repo](https://github.com/st-tech/zr-obp)
- BanditLib (research-grade implementations of MAB / CB algorithms). [Repo](https://github.com/david-cortes/contextualbandits)
- MABWiser (Fidelity Investments open-source CB library). [Repo](https://github.com/fidelity/mabwiser)

## Books and tutorials

- Slivkins. *Introduction to Multi-Armed Bandits.* Foundations and Trends in ML, 2019. [arXiv](https://arxiv.org/abs/1904.07272) — the engineering-readable bandit textbook.
- Lattimore, Szepesvári. *Bandit Algorithms.* Cambridge, 2020. [book](https://tor-lattimore.com/downloads/book/book.pdf) — the comprehensive bandit reference; free PDF.
- Sutton, Barto. *Reinforcement Learning: An Introduction.* 2nd ed., MIT Press, 2018. [book](http://incompleteideas.net/book/the-book-2nd.html) — the RL reference.
- Chuklin, Markov, de Rijke. *Click Models for Web Search.* Morgan & Claypool, 2015. [book](https://clickmodels.weebly.com/) (also cited in mod-107 ch. 05).
- OpenAI Spinning Up (applied deep-RL tutorial). [Site](https://spinningup.openai.com/)

## Industry engineering posts (context)

- Meta Engineering — ReAgent / Horizon posts. [Engineering Blog](https://engineering.fb.com/) (various posts on applied RL for notifications, ranking, infrastructure).
- Microsoft — Decision Service / Personalizer. [Docs](https://learn.microsoft.com/en-us/azure/cognitive-services/personalizer/) · [Research](https://www.microsoft.com/en-us/research/project/decision-service/)
- Google — RecSim and SlateQ papers (above); various engineering posts on YouTube recommendations.
- Netflix Tech Blog. [Medium](https://netflixtechblog.com/) — posts on recommendation experimentation and bandits.
- Spotify R&D (bandits for playlist recommendation; various engineering posts).
- Yahoo! Front Page Today Module (chapter 03 / Li et al.) — the canonical LinUCB deployment case study.
