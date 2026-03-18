%%%%%%%% ICML 2025 EXAMPLE LATEX SUBMISSION FILE %%%%%%%%%%%%%%%%%

\documentclass{article}

% Recommended, but optional, packages for figures and better typesetting:
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{subfigure}
\usepackage{booktabs} % for professional tables

% hyperref makes hyperlinks in the resulting PDF.
% If your build breaks (sometimes temporarily if a hyperlink spans a page)
% please comment out the following usepackage line and replace
% \usepackage{icml2025} with \usepackage[nohyperref]{icml2025} above.
\usepackage{hyperref}


% Attempt to make hyperref and algorithmic work together better:
\newcommand{\theHalgorithm}{\arabic{algorithm}}

% Use the following line for the initial blind version submitted for review:
\usepackage{icml2025}

% If accepted, instead use the following line for the camera-ready submission:
% \usepackage[accepted]{icml2025}

% For theorems and such
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{mathtools}
\usepackage{amsthm}
\usepackage{booktabs} % Add this in your preamble
% if you use cleveref..
\usepackage{booktabs}
\usepackage{siunitx}
\usepackage[capitalize,noabbrev]{cleveref}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% THEOREMS
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
\theoremstyle{plain}
\newtheorem{theorem}{Theorem}[section]
\newtheorem{proposition}[theorem]{Proposition}
\newtheorem{lemma}[theorem]{Lemma}
\newtheorem{corollary}[theorem]{Corollary}
\theoremstyle{definition}
\newtheorem{definition}[theorem]{Definition}
\newtheorem{assumption}[theorem]{Assumption}
\theoremstyle{remark}
\newtheorem{remark}[theorem]{Remark}

% Todonotes is useful during development; simply uncomment the next line
%    and comment out the line below the next line to turn off comments
%\usepackage[disable,textsize=tiny]{todonotes}
\usepackage[textsize=tiny]{todonotes}


% The \icmltitle you define below is probably too long as a header.
% Therefore, a short form for the running title is supplied here:
\icmltitlerunning{Submission and Formatting Instructions for ICML 2025}

\begin{document}

\twocolumn[
\icmltitle{Context Bootstrapped Reinforcement Learning from Verifiable Rewards.}

% It is OKAY to include author information, even for blind
% submissions: the style file will automatically remove it for you
% unless you've provided the [accepted] option to the icml2025
% package.

% List of affiliations: The first argument should be a (short)
% identifier you will use later to specify author affiliations
% Academic affiliations should list Department, University, City, Region, Country
% Industry affiliations should list Company, City, Region, Country

% You can specify symbols, otherwise they are numbered in order.
% Ideally, you should not use this facility. Affiliations will be numbered
% in order of appearance and this is the preferred way.
\icmlsetsymbol{equal}{*}

\begin{icmlauthorlist}
\icmlauthor{Firstname1 Lastname1}{equal,yyy}
\icmlauthor{Firstname2 Lastname2}{equal,yyy,comp}
\icmlauthor{Firstname3 Lastname3}{comp}
\icmlauthor{Firstname4 Lastname4}{sch}
\icmlauthor{Firstname5 Lastname5}{yyy}
\icmlauthor{Firstname6 Lastname6}{sch,yyy,comp}
\icmlauthor{Firstname7 Lastname7}{comp}
%\icmlauthor{}{sch}
\icmlauthor{Firstname8 Lastname8}{sch}
\icmlauthor{Firstname8 Lastname8}{yyy,comp}
%\icmlauthor{}{sch}
%\icmlauthor{}{sch}
\end{icmlauthorlist}

\icmlaffiliation{yyy}{Department of XXX, University of YYY, Location, Country}
\icmlaffiliation{comp}{Company Name, Location, Country}
\icmlaffiliation{sch}{School of ZZZ, Institute of WWW, Location, Country}

\icmlcorrespondingauthor{Firstname1 Lastname1}{first1.last1@xxx.edu}
\icmlcorrespondingauthor{Firstname2 Lastname2}{first2.last2@www.uk}

% You may provide any keywords that you
% find helpful for describing your paper; these are used to populate
% the "keywords" metadata in the PDF but will not be shown in the document
\icmlkeywords{Machine Learning, ICML}

\vskip 0.3in
]

% this must go after the closing bracket ] following \twocolumn[ ...

% This command actually creates the footnote in the first column
% listing the affiliations and the copyright notice.
% The command takes one argument, which is text to display at the start of the footnote.
% The \icmlEqualContribution command is standard text for equal contribution.
% Remove it (just {}) if you do not need this facility.

%\printAffiliationsAndNotice{}  % leave blank if no need to mention equal contribution
\printAffiliationsAndNotice{\icmlEqualContribution} % otherwise use the standard text.

\begin{abstract}
This document provides a basic paper template and submission guidelines.
Abstracts must be a single paragraph, ideally between 4--6 sentences long.
Gross violations will trigger corrections at the camera-ready phase.

Figures

1. Pareto frontier diagram showing CBRL dominates Baseline GRPO 
2. Motivation diagram explaining the cold start problem and the need for context bootstrapping 
3. Main results table showing trained CBRL models outperform baseline GRPOed models 
4. Ablation study on the best most representative environment (possibly qwen on arc1d) the impact of 
    (a) number of few-shot examples 
    (b) diversity of few-shot bank 
    (c) annealing params 

\end{abstract}

\section{Introduction}

Reinforcement Learning from Verifiable Rewards (RLVR) has emerged as a highly successful strategy for training Large Language Models (LLMs) to solve reasoning problems. In this approach, an LLM receives a reasoning problem $q$ and generates large token sequences to produce an answer. The model receives a binary reward based on whether its generated answer $\tilde{a}$ matches the ground truth answer $a$, enabling the LLM to learn through exploratory token generation. However, existing RLVR approaches suffer from a critical cold-start problem: LLMs struggle to generate sufficient positive rollouts during initial exploration, resulting in either training failure or prohibitively slow convergence. Current methods address this by incorporating a Supervised Fine-Tuning (SFT) stage to warm-start the model before RLVR training. Unfortunately, this approach undermines RLVR's primary advantage—the elimination of labeled training data—as it reintroduces substantial data collection overhead requiring extensive human annotations.

The cold-start problem is particularly severe for complex reasoning tasks where base model performance is near zero, making exploration-based learning nearly impossible without warm-starting. This creates a fundamental tension: RLVR promises to eliminate the need for labeled data, yet practical deployment requires thousands of annotated demonstrations for SFT. Moreover, the two-stage pipeline doubles engineering complexity and resource requirements, requiring separate training runs, hyperparameter tuning, and checkpoint management before RL can begin.

We propose \textbf{Context Bootstrapped Reinforcement Learning (CBRL)}, which leverages the In-Context Learning (ICL) capabilities of LLMs to address the cold-start problem without requiring a separate SFT stage. Rather than requiring thousands of demonstrations for SFT, CBRL uses a small bank of few-shot examples that are dynamically injected into training prompts with decreasing probability as training progresses. This allows the model to bootstrap exploration early in training while gradually internalizing reasoning patterns into its parameters.

Through experiments on two model families (Qwen and Llama) across five challenging reasoning tasks, we demonstrate that: (1) CBRL consistently outperforms baseline GRPO training, with improvements most pronounced on the hardest tasks, (2) CBRL eliminates the need for a separate SFT stage while using orders of magnitude fewer annotated examples, and (3) CBRL produces more coherent and interpretable chain-of-thought reasoning compared to standard GRPO training, which often generates unreadable token sequences during exploration.

\section{Context Bootstrapped Reinforcement Learning}

The standard pipeline for post-training language models on complex reasoning tasks follows a two-stage paradigm: supervised fine-tuning (SFT) on demonstration data, then reinforcement learning for task-specific optimization. While effective, this approach has significant limitations. SFT requires thousands of high-quality demonstrations that are expensive to collect, particularly for specialized domains. Moreover, SFT encourages memorization—models overfit to specific examples, leading to brittleness on novel problem variations. Finally, the two-stage pipeline doubles engineering complexity and resource requirements, requiring separate training runs, hyperparameter tuning, and checkpoint management before RL can begin.

However, LLMs are capable of In-Context Learning (ICL). Given a few demonstrations in the prompt, pre-trained LLMs adapt to new tasks without parameter updates. This suggests an alternative: rather than warming up the model for a particular task through SFT, we can leverage ICL exemplars to bootstrap RL training directly from a base pre-trained model. Context Bootstrapped Reinforcement Learning (CBRL) replaces the SFT stage with dynamic in-context learning during RL. CBRL uses few-shot examples as temporary scaffolding that is progressively reduced as training progresses, forcing the model to internalize reasoning patterns into its parameters.

Specifically, CBRL injects few-shot examples into training prompts according to a curriculum schedule. For each task domain, we construct a bank $\mathcal{B}$ of solved examples, where each $e \in \mathcal{B}$ contains a problem statement $q$, reasoning trace $r$, and answer $a$. The bank can be constructed from expert demonstrations, stronger model solutions, or hand-crafted instances—any source that demonstrates the desired reasoning structure.

At each training step, with probability $p_t$, we sample $k$ examples $\{e_1, \ldots, e_k\} \sim \text{Uniform}(\mathcal{B})$ and prepend them to the query as conversation pairs. The policy generates completions on this augmented prompt, with rewards computed solely on the generated response. This stochastic injection ensures the policy experiences both standalone and example-augmented prompts, preventing over-reliance on demonstrations.

The injection probability $p_t$ follows a curriculum schedule implemented through linear annealing:

$$p_t = p_{\text{start}} + \frac{t-1}{T-1}(p_{\text{end}} - p_{\text{start}})$$

where $p_{\text{start}}$ is the initial injection probability (typically high, e.g., 0.5-1.0), $p_{\text{end}}$ is the final injection probability (typically 0.0), $T$ is the total training budget, and $t$ is the current training step. This schedule creates a natural learning progression: early in training when the policy is weakest, examples appear frequently ($p \approx p_{\text{start}}$), providing strong guidance toward effective solution strategies. As training progresses and the policy improves, injection frequency decreases, forcing the model to solve problems more independently. By the end of training ($t = T$), injection probability reaches $p_{\text{end}}$, and the policy must rely almost entirely on its internalized knowledge. This curriculum is adaptive to different training budgets—the annealing rate automatically adjusts to the total number of steps $T$.


Algorithm~\ref{alg:cbrl} summarizes the full CBRL training pipeline.

\begin{algorithm}[h]
\caption{Context Bootstrapped Reinforcement Learning}
\label{alg:cbrl}
\begin{algorithmic}[1]
\STATE \textbf{Input:} base policy $\pi_\theta$, environment distribution $\mathcal{E}$, few-shot bank $\mathcal{B}$, annealing schedule $\{p_t\}_{t=1}^T$, bank sample size $k$, mini-batch size $m$
\FOR{$t = 1$ to $T$}
    \STATE Draw mini-batch $\{q_i\}_{i=1}^m \sim \mathcal{E}$
    \STATE Set injection probability $p \leftarrow p_t$
    \FOR{each $q_i$}
        \STATE $E_i \leftarrow \textsc{UniformSample}(\mathcal{B}, k)$
        \STATE $b_i \leftarrow \text{Bernoulli}(p)$
        \STATE $x_i \leftarrow \textsc{Compose}(b_i, E_i, q_i)$
    \ENDFOR
    \STATE $\mathcal{D}_t \leftarrow \textsc{RolloutBatch}(\pi_\theta, \{x_i\}_{i=1}^m)$
    \STATE $\pi_\theta \leftarrow \textsc{PolicyUpdate}(\pi_\theta, \mathcal{D}_t)$
\ENDFOR
\STATE \textbf{return} $\pi_\theta$
\end{algorithmic}
\end{algorithm}


A critical advantage of CBRL is its algorithm-agnostic design. The method modifies only the input distribution during training, augmenting prompts with in-context examples, without changing the underlying RL objective, loss functions, model architecture, or optimization procedure. The policy gradient algorithm (whether PPO, GRPO, DPO, or others) operates normally on augmented prompts, computing gradients and updating parameters according to its standard procedure. From the optimizer's perspective, CBRL simply changes the input space, treating augmented prompts as another form of training data. This transparency makes CBRL trivially compatible with any policy gradient method and allows it to compose with other training techniques (e.g., value function learning, KL regularization, reward shaping) without modification.

Importantly, during inference, the trained policy generates completions without injected examples, having internalized the reasoning patterns demonstrated during training, so there is no additional computational cost or context consumption at test time.

% [OPT] Specific explanation for single-turn and multi-turn environments 

\section{Experimental Setup}

% \begin{table}[t]
% \centering
% \caption{Environment selection for Context Bootstrapped Reinforcement Learning. We select environments where Qwen2.5-3B-Instruct exhibits low baseline performance but demonstrates measurable improvement with few-shot examples ($\Delta = \text{Few-shot} - \text{Baseline}$). This ensures the tasks are sufficiently challenging to benefit from learning while remaining tractable for improvement through context bootstrapping.}
% \label{tab:env_selection}
% \begin{tabular}{lccc}
% \hline
% \textbf{Environment} & \textbf{Baseline} & \textbf{w/ Few-shot} & \textbf{$\Delta$} \\
% \hline
% \texttt{arc\_1d}            & 0.031 & 0.094 & 0.063 \\
% \texttt{manipulate\_matrix} & 0.007 & 0.062 & 0.055 \\
% \texttt{spell\_backward}    & 0.000 & 0.062 & 0.062 \\
% \texttt{word\_sorting}      & 0.000 & 0.062 & 0.062 \\
% \texttt{puzzle24}           & 0.000 & 0.062 & 0.062 \\
% \hline
% \end{tabular}
% \end{table}
\subsection{Environments}
\begin{table}[t]
\centering
\caption{Environment selection for Context Bootstrapped Reinforcement Learning. We select environments where Qwen2.5-3B-Instruct exhibits low baseline performance but demonstrates measurable improvement with few-shot examples ($\Delta = \text{Few-shot} - \text{Baseline}$). This ensures the tasks are sufficiently challenging to benefit from learning while remaining tractable for improvement through context bootstrapping.}
\label{tab:env_selection}
\setlength{\tabcolsep}{5pt}
\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Environment} & \textbf{Baseline} & \textbf{w/ Few-shot} & \textbf{$\Delta$} \\
\midrule
\texttt{arc\_1d}            & 0.031 & 0.094 & 0.063 \\
\texttt{manipulate\_matrix} & 0.007 & 0.062 & 0.055 \\
\texttt{spell\_backward}    & 0.000 & 0.062 & 0.062 \\
\texttt{word\_sorting}      & 0.000 & 0.062 & 0.062 \\
\texttt{puzzle24}           & 0.000 & 0.062 & 0.062 \\
\bottomrule
\end{tabular}%
}
\end{table}

We train and evaluate Context Bootstrapped Reinforcement Learning on five challenging reasoning environments. Table~\ref{tab:env_selection} shows that Qwen2.5-3B-Instruct achieves near-zero baseline performance on all selected tasks, making them suitable testbeds for our approach. Below we describe each environment and its configuration:

\textbf{ARC-1D.} A 1D version of the ARC AGI challenge. Each problem presents $k$ input-output examples of number arrays and requires inferring the underlying transformation pattern to correctly transform a new input array. Array sizes range from 10 to 30 elements.

\textbf{Manipulate Matrix.} Each problem specifies a sequence of matrix operations to apply to an initial grid, requiring the final result after all transformations. Grids range from 2×2 to 10×10, and each problem involves between 1 and 10 operations.

\textbf{Word Sorting.} Each problem provides a randomly generated list of words that must be sorted into alphabetical order. Lists contain 3 to 10 words, with each word ranging from 3 to 12 characters in length.

\textbf{Spell Backward.} Each problem provides a single randomly generated word that must be reversed. Words range from 3 to 10 characters in length.

\textbf{Puzzle24.} The standard "24-game" where each problem provides four integers that must be combined using $+, -, \times, \div$ to reach exactly 24. Integers range from 1 to 10.

We use the Reasoning-Gym (RG) implementation of these environments. We evaluate correctness using RG's built-in programmatic verifier (Acc@1), which returns 1.0 for exact matches and 0.0 otherwise, unless specified otherwise.

\subsection{Training Details}
% [OPT] Multiturn environment hyperparameters 
\textbf{Baseline: } We train our models using Group Relative Policy Optimization (GRPO)~\cite{deepseekmath, deepseekr1} with the following configuration. We generate $n \in \{4\}$ rollouts per prompt using temperature $\tau = 1.0$ with unrestricted nucleus sampling ($p = 1.0$, $k = -1$). The advantage estimator operates with discount factor $\gamma = 1.0$ and GAE parameter $\lambda = 1.0$. We employ a dual KL divergence regularization scheme: a fixed KL penalty coefficient $\beta_{\text{penalty}} = 0.001$ during advantage computation and an explicit low-variance KL loss term with coefficient $\beta_{\text{loss}} = 0.001$ added to the actor objective. Policy optimization is performed via single-epoch GRPO updates with clipping parameter $\epsilon = 0.2$, entropy coefficient $c_{\text{ent}} = 0.001$, and learning rate $\alpha = 10^{-6}$. All models are trained for 500 steps with mini-batch size 16, using FSDP for distributed training across 4 GPUs with tensor parallelism for vLLM rollouts.

\textbf{CBRL: } We implement the CBRL algorithm on top of the GRPO configuration. The training starts with the initial probability of Few Shot injection $p = 0.5$ and linearly anneals to $0.0$ as the training budget of 500 steps is reached. Each injection samples 2 few-shot examples from the few-shot bank of the respective environment. We report ablation studies varying the value $p$, the size of the few-shot bank, and the training step budget. 

\subsection{Constructing the few-shot bank}
To construct the few-shot bank, we sample $n$ examples from all 5 environments, and pass them to GPT-5 along with the final answer and meta-data, and ask it to generate a reasoning trace that forward reasons from the question to the final answer. Each tuplet $\langle q, r, a\rangle$ is saved to the memory bank.


\section{Results}

\begin{table*}[t]
\centering
\caption{Success rates (\%) on reasoning environments for \textbf{Qwen2.5-3B-Instruct} and \textbf{Llama-3.2-3B-Instruct} using GRPO (baseline) vs.\ CBRL GRPO (ours).}
\label{tab:sr_results_both_models}
\setlength{\tabcolsep}{7pt}
\small
\begin{tabular}{@{}l
S[table-format=3.2]
S[table-format=3.2]
S[table-format=3.2]
S[table-format=3.2]
@{}}
\toprule
& \multicolumn{2}{c}{\textbf{Qwen2.5-3B-Instruct}} & \multicolumn{2}{c}{\textbf{Llama-3.2-3B-Instruct}} \\
\cmidrule(lr){2-3} \cmidrule(l){4-5}
\textbf{Environment} & \textbf{GRPO (\%)} & \textbf{CBRL GRPO (\%)} & \textbf{GRPO (\%)} & \textbf{CBRL GRPO (\%)} \\
\midrule
Arc-1D            & 26.00   & \bfseries \textbf{30.66}   & 17.00  & \bfseries \textbf{24.00}  \\
Manipulate Matrix & 6.00   & \bfseries \textbf{10.00}   & 3.33   & \bfseries \textbf{8.33}   \\
Spell Backward    & 51.00  & \bfseries   & 95.66  & \bfseries \textbf{96.99}  \\
Word Sorting      & 53.33  & \bfseries \textbf{75.66}   & 80.66  & \bfseries \textbf{84.33}  \\
Puzzle24          &   & \bfseries   & 20.66  & \bfseries \textbf{22.00}  \\
\bottomrule
\end{tabular}
\end{table*}

\subsection{CBRL Outperforms Baseline GRPO Training on challenging environments.}
Across all environments under consideration, CBRL consistently outperforms baseline GRPO training in environments with low initial baseline model scores and small but measurable improvements with few-shot examples. The performance is especially more pronounced as the difficulty level (as evaluated by the scores obtained by trained models) increases. For instance, the Manipulate Matrix and Arc-1D environments show the most pronounced gains from using CBRL in both model families. 


\subsection{Controlling readability of model outputs using CBRL.}

\subsection{Effect of initial injection probability on CBRL training}

Table \ref{tab:injection_probability} shows the performance obtained by Qwen2.5-3B-Instruct after 500 steps of training with varying initial injection probability. We observe the performance increases as the injection probability increases from 0 to 0.5 and then starts falling. 

\begin{table}[t]
\centering
\caption{Success Rate of Qwen2.5-3B-Instruct on ARC-1D under varying initial injection probabilities.}
\label{tab:injection_probability}
\begin{tabular}{cc}
\toprule
\textbf{$p_t$} & \textbf{Success Rate} \\
\midrule
0.00 & 0.26 \\
0.25 & \\
0.50 & \textbf{0.3066} \\
0.75 & 0.2133 \\
1.00 & 0.23 \\
\bottomrule
\end{tabular}
\end{table}


\subsection{Impact of Few-shot bank diversity and size on CBRL training.}

\section{Related Work}

\section{Conclusion}

\section*{Accessibility}
Authors are kindly asked to make their submissions as accessible as possible for everyone including people with disabilities and sensory or neurological differences.
Tips of how to achieve this and what to pay attention to will be provided on the conference website \url{http://icml.cc/}.

\section*{Software and Data}

If a paper is accepted, we strongly encourage the publication of software and data with the
camera-ready version of the paper whenever appropriate. This can be
done by including a URL in the camera-ready copy. However, \textbf{do not}
include URLs that reveal your institution or identity in your
submission for review. Instead, provide an anonymous URL or upload
the material as ``Supplementary Material'' into the OpenReview reviewing
system. Note that reviewers are not required to look at this material
when writing their review.

% Acknowledgements should only appear in the accepted version.
\section*{Acknowledgements}

\textbf{Do not} include acknowledgements in the initial version of
the paper submitted for blind review.

If a paper is accepted, the final camera-ready version can (and
usually should) include acknowledgements.  Such acknowledgements
should be placed at the end of the section, in an unnumbered section
that does not count towards the paper page limit. Typically, this will 
include thanks to reviewers who gave useful comments, to colleagues 
who contributed to the ideas, and to funding agencies and corporate 
sponsors that provided financial support.

\section*{Impact Statement}

Authors are \textbf{required} to include a statement of the potential 
broader impact of their work, including its ethical aspects and future 
societal consequences. This statement should be in an unnumbered 
section at the end of the paper (co-located with Acknowledgements -- 
the two may appear in either order, but both must be before References), 
and does not count toward the paper page limit. In many cases, where 
the ethical impacts and expected societal implications are those that 
are well established when advancing the field of Machine Learning, 
substantial discussion is not required, and a simple statement such 
as the following will suffice:

``This paper presents work whose goal is to advance the field of 
Machine Learning. There are many potential societal consequences 
of our work, none which we feel must be specifically highlighted here.''

The above statement can be used verbatim in such cases, but we 
encourage authors to think about whether there is content which does 
warrant further discussion, as this statement will be apparent if the 
paper is later flagged for ethics review.


% In the unusual situation where you want a paper to appear in the
% references without citing it in the main text, use \nocite
\nocite{langley00}

\bibliography{example_paper}
\bibliographystyle{icml2025}


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% APPENDIX
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
\newpage
\appendix
\onecolumn
\section{You \emph{can} have an appendix here.}

You can have as much text here as you want. The main body must be at most $8$ pages long.
For the final version, one more page can be added.
If you want, you can use an appendix like this one.  

The $\mathtt{\backslash onecolumn}$ command above can be kept in place if you prefer a one-column appendix, or can be removed if you prefer a two-column appendix.  Apart from this possible change, the style (font size, spacing, margins, page numbering, etc.) should be kept the same as the main body.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


\end{document}


% This document was modified from the file originally made available by
% Pat Langley and Andrea Danyluk for ICML-2K. This version was created
% by Iain Murray in 2018, and modified by Alexandre Bouchard in
% 2019 and 2021 and by Csaba Szepesvari, Gang Niu and Sivan Sabato in 2022.
% Modified again in 2023 and 2024 by Sivan Sabato and Jonathan Scarlett.
% Previous contributors include Dan Roy, Lise Getoor and Tobias
% Scheffer, which was slightly modified from the 2010 version by
% Thorsten Joachims & Johannes Fuernkranz, slightly modified from the
% 2009 version by Kiri Wagstaff and Sam Roweis's 2008 version, which is
% slightly modified from Prasad Tadepalli's 2007 version which is a
% lightly changed version of the previous year's version by Andrew
% Moore, which was in turn edited from those of Kristian Kersting and
% Codrina Lauth. Alex Smola contributed to the algorithmic style files.
