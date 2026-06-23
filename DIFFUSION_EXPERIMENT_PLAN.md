YOU SHOULD READ THE PLAN IN UTF-8. Don't move on until you see the full correctly decoded plan!!

---


Да, давай теперь делать не “ещё один героический ProteinMPNN-ритуал”, а нормальный **pmpnndiff-centered план**: frozen diffusion inverse folding model, поверх неё лёгкая order-policy, плюс аккуратный P2-style remasking. Главная дисциплина: **сначала всё, что работает без обучения или с tiny-head**, потом уже hidden states, remasking-head, PAPL и прочие способы испортить себе выходные.

---

# 0. Что берём из каких статей

**pmpnndiff / Fast non-autoregressive inverse folding with discrete diffusion**
Берём как базу: inverse folding как absorbing-state discrete diffusion, ProteinMPNN fine-tuned под diffusion, strided sampling, purity prior. Они сами пишут, что ProteinMPNN AR sampling можно видеть как absorbing diffusion с uniform order, а их diffusion sampling начинается с fully masked sequence и unmask-ит residues по decoding order. Purity prior у них это confidence-based порядок: модель выбирает позиции, где уверенность выше. ([arXiv][1])

**Adaptive Order Policies for Masked Diffusion**
Берём идею tiny policy head поверх frozen denoiser: policy-only training, маленькая MLP на confidence + hidden states, objective через denoiser CE-loss, чтобы policy выбирала позиции, где denoiser likely correct. У них прямо сказано: lightweight policy layer, few extra parameters, policy-only поверх pretrained MDM, а архитектура policy — per-token MLP по max log-prob и hidden states last layer. ([arXiv][2])

**P2 / Path Planning for Masked Diffusion Model Sampling**
Берём remasking/refinement: planner выбирает не только masked positions для раскрытия, но и уже unmasked positions, которые стоит оставить или снова замаскировать. В P2 ancestral sampling = no remasking, greedy = denoiser как mask planner, RDM/self-planning = denoiser для mask и unmask planning; P2 явно разделяет masked и unmasked planner. ([arXiv][3])

**MaskGIT / Demystifying MaskGIT sampler**
Берём baseline-идею choose-then-sample / confidence-based unmasking, но не как главную новизну. Demystifying MaskGIT формулирует “choose-then-sample”: сначала выбрать позиции, потом сэмплировать токены. ([OpenReview][4])

**PAPL / Planner Aware Path Learning**
Оставляем optional: если frozen policy дала сигнал, можно fine-tune denoiser planner-aware loss-ом. PAPL говорит, что inference-time planners создают mismatch с uniform training paths, и предлагает простую модификацию diffusion loss; repo показывает буквально reweighting per-token loss через detached confidence. ([arXiv][5])

**LoMDM / learnable-order masked diffusion**
Только related work. Совместно учить order и denoiser from scratch для курсовой не надо. Это уже не курсовая, это просьба к железу вызвать скорую.

---

# 1. Общая постановка

Есть target backbone:

[
X
]

и частично заполненная последовательность:

[
x_t \in (\mathcal A \cup {\mathtt{MASK}})^L,
]

где (\mathcal A) — 20 аминокислот.

Frozen pmpnndiff denoiser:

[
D_\theta(a_i \mid x_t, X)
]

выдаёт logits/probabilities по аминокислотам для каждой позиции.

На шаге (t):

[
p_i^t(a)=D_\theta(a\mid x_t,X)_i.
]

Candidate token:

[
y_i^t =
\arg\max_a p_i^t(a)
]

или sampling:

[
y_i^t\sim p_i^t(\cdot).
]

Order-policy выдаёт score позиции:

[
r_i^t = G_\psi(i, x_t, y^t, X, p_i^t, h_i^t, e_i).
]

Дальше выбираем, какие позиции держать раскрытыми:

[
U_t = \operatorname{TopK}_{\kappa(t)}(r_1^t,\dots,r_L^t),
]

и обновляем:

[
x_{t+1,i}
=========

\begin{cases}
y_i^t, & i\in U_t,\
\mathtt{MASK}, & i\notin U_t.
\end{cases}
]

Это P2-style версия. В monotone версии unmasked позиции никогда не возвращаются в mask.

---

# 2. Главная осторожность про remasking

Твоя интуиция правильная: **MLP, обученная выбирать masked positions для unmasking, нельзя автоматически применять к уже сгенерированным unmasked positions**. Там другой distribution shift:

* masked position input:
  [
  x_{t,i}=\mathtt{MASK}
  ]
* unmasked generated position input:
  [
  x_{t,i}=a,\quad a\text{ может быть неправильной аминокислотой}
  ]

Если MLP училась только на masked positions, то на unmasked токенах она может выдавать мусор с уверенностью налогового инспектора.

Поэтому безопасная схема такая:

[
\boxed{
\text{MLP для unmasking, отдельная простая heuristic для remasking}
}
]

А не “одна MLP всем рулит”.

---

# 3. Минимальный sampler без обучения

Сначала делаем несколько baselines, чтобы потом не выяснилось, что обученная голова героически проиграла `log p`, как CMA уже однажды устроила маленький спектакль.

## 3.1. Baseline A: pmpnndiff purity

Оригинальный pmpnndiff:

[
r_i = \operatorname{purity}_i
]

где purity — confidence модели относительно других индексов. Это обязательный baseline, потому что сама статья показывает, что purity улучшает recovery/designability относительно diffusion без purity. ([arXiv][1])

## 3.2. Baseline B: pmax-first

[
r_i = \log p_{\max,i}
=====================

\log \max_a p_i(a).
]

Это почти то, что у тебя уже оказалось сильным в ProteinMPNN.

## 3.3. Baseline C: margin-first

[
r_i =
\log p_i(a_{(1)})-\log p_i(a_{(2)}),
]

где (a_{(1)}), (a_{(2)}) — top-1 и top-2 аминокислоты.

## 3.4. Baseline D: entropy-low-first

[
r_i =
-H_i
====

\sum_a p_i(a)\log p_i(a).
]

Чем ниже entropy, тем раньше раскрываем.

Adaptive Order Policies прямо перечисляет top probability, margin и entropy как распространённые heuristic scores для masked diffusion order selection. ([arXiv][2])

---

# 4. Первый P2-style remasking без обучения

Тут важно не делать глупость вида “просто применим unmask MLP к уже раскрытым токенам”. Без обучения keep/remask-head лучше сделать split-budget.

На шаге (t):

* (U) — уже unmasked positions;
* (M) — masked positions;
* target number of unmasked positions:
  [
  n_t = \lfloor \kappa(t)L \rfloor.
  ]

Делаем два score-а:

[
s_i^{\text{add}},\quad i\in M
]

для раскрытия новых позиций,

[
s_i^{\text{keep}},\quad i\in U
]

для сохранения уже раскрытых позиций.

Потом:

1. выбрать bottom-(r_t) среди (U) для remask:
   [
   R_t = \operatorname{BottomK}_{r_t}(s_i^{\text{keep}})
   ]

2. выбрать новые masked positions:
   [
   A_t = \operatorname{TopK}_{n_t-|U|+|R_t|}(s_i^{\text{add}})
   ]

3. обновить:
   [
   U_{t+1}=(U\setminus R_t)\cup A_t.
   ]

Это лучше, чем unified top-k по всем позициям, потому что scores masked/unmasked могут быть на разных шкалах. Сравнивать их напрямую — это как сравнивать pLDDT и настроение аспиранта: оба числа, но лучше не надо.

---

# 5. Remasking variants

## Variant R0: no remasking

Обычная monotone diffusion:

[
U_{t+1}\supseteq U_t.
]

Это pmpnndiff-like baseline.

## Variant R1: stored generation confidence

Когда позиция (i) впервые раскрыта, сохраняем:

[
c_i^{\text{gen}} =
\log p_i^{t_i}(x_i \mid x_{t_i},X).
]

Для keep:

[
s_i^{\text{keep}} = c_i^{\text{gen}}.
]

Remask-аем bottom fraction:

[
\rho \in {0.02,0.05,0.10,0.20}.
]

Плюс можно добавить decay:

[
s_i^{\text{keep}} =
c_i^{\text{gen}}-\lambda_{\text{age}}(t-t_i).
]

Это cheap, one-pass, без доп. обучения.

Минус: если токен был сгенерирован уверенно, но оказался плохим, мы его не поймаем. Но это всё ещё нормальный baseline.

## Variant R2: current logits keep score

Если pmpnndiff реально выдаёт meaningful logits для unmasked позиций, можно:

[
s_i^{\text{keep}} =
\log p_i^t(x_i).
]

Но это надо проверить. В masked diffusion часто denoiser по определению “retains unmasked positions”; Adaptive Order Policies тоже пишет, что clean-data approximation сохраняет unmasked positions. Если implementation clamp-ит unmasked logits в one-hot, этот score бесполезен. ([arXiv][2])

Диагностика:

[
\operatorname{AUC}\left(\log p_i^t(x_i),\ \mathbf 1[x_i=s_i^\star]\right)
]

на generated partial states. Если AUC около 0.5 или logits почти константные, R2 в мусорку.

## Variant R3: block-probe remasking

Это более честный вариант.

Берём subset подозрительных unmasked позиций:

[
B_t \subset U_t
]

например bottom по stored confidence. Создаём probe input:

[
\tilde x_t:
\quad
\tilde x_{t,i}=\mathtt{MASK}\ \text{для }i\in B_t,
\quad
\tilde x_{t,j}=x_{t,j}\ \text{иначе}.
]

Делаем **один дополнительный denoiser pass**:

[
\tilde p_i(a)=D_\theta(a\mid \tilde x_t,X)_i.
]

Keep score:

[
s_i^{\text{keep-probe}} =
\log \tilde p_i(x_i),
\quad i\in B_t.
]

Remask bottom among (B_t).

Это не (L) forward pass-ов, а один extra pass на step. Дороже, но ещё терпимо. Вот это нормальный способ проверить “стоит ли текущий residue, если я его временно скрываю”.

## Variant R4: learned keep-head

Только если R1/R3 дали сигнал.

Отдельная head:

[
K_\omega(z_i^{U})\to \Pr[x_i\text{ correct}].
]

Тренируется не на native partial states, а на **corrupted/generated partial states**, где unmasked токены могут быть неправильными:

[
z_i^{\text{keep}}=\mathbf 1[x_i=s_i^\star].
]

Loss:

[
\mathcal L_{\text{keep}}
========================

-\sum_{i\in U}
\left[
z_i\log K_\omega(z_i^U)
+
(1-z_i)\log(1-K_\omega(z_i^U))
\right].
]

Это уже вторая стадия. В MVP не начинать отсюда, потому что иначе опять окажется, что вся курсовая — это обучение классификатора на трёх с половиной ошибочных residues.

---

# 6. Learned unmasking policy

Главный обучаемый блок:

[
s_i^{\text{add}}
================

\log p_{\max,i}
+
\lambda_\Delta \tanh \Delta_\psi(z_i).
]

Это **residual over log p**.

Почему residual важен: pmax/purity уже сильный baseline. Если учить score from scratch:

[
s_i=\Delta_\psi(z_i),
]

то на малых данных голова легко выучит “что-то похожее на surface_first”, а потом мы будем смотреть на таблицу и грустить в формате CSV.

---

## 6.1. Features для MLP

Скалярные признаки:

[
z_i^{\text{scalar}}
===================

[
\log p_{\max,i},
\operatorname{margin}_i,
H_i,
t/T,
|M_t|/L,
\mathbf 1[i\in M_t],
\deg_i,
\operatorname{SASA}_i,
\operatorname{DSSP}_i,
d_i^{\text{unmasked}},
n_i^{\text{unmasked-neigh}},
\operatorname{frontier}_i
].
]

Где:

[
d_i^{\text{unmasked}}
=====================

\min_{j\in U_t} d_{\text{graph}}(i,j),
]

[
n_i^{\text{unmasked-neigh}}
===========================

|\mathcal N(i)\cap U_t|,
]

[
\operatorname{frontier}_i
=========================

\mathbf 1[|\mathcal N(i)\cap U_t|>0].
]

Можно добавить твои CMA features как обычные признаки:

[
z_i =
[z_i^{\text{scalar}}, z_i^{\text{CMA}}].
]

Не как teacher, а как input. CMA уже продемонстрировал свою педагогическую беспомощность.

---

## 6.2. Hidden states

Если pmpnndiff позволяет достать hidden states, добавляем:

[
h_i^t \in \mathbb R^d.
]

Проблема переменной длины белков вообще не проблема, если policy per-residue:

[
\Delta_\psi(z_i,h_i)
]

применяется независимо к каждому residue. Для белка длины (L) получаем tensor:

[
H^t\in \mathbb R^{L\times d}.
]

MLP работает по строкам:

[
\Delta_i = \operatorname{MLP}([z_i, P h_i]),
]

где (P) — projection:

[
P:\mathbb R^d\to \mathbb R^{d_p},
\quad d_p\in{16,32,64}.
]

Батчинг делается padding + mask:

[
H_{\text{batch}}\in \mathbb R^{B\times L_{\max}\times d},
]

и loss/scores считаются только там, где residue mask валиден. Всё. Никакой fixed protein length не нужен.

Практический вариант:

[
\tilde h_i =
\operatorname{LayerNorm}(W_h h_i),
]

[
z_i^{\text{final}} =
[z_i^{\text{scalar}},\tilde h_i].
]

Глобальные признаки можно повторить на каждую позицию:

[
g =
[
L,\ |M_t|/L,\ t/T,\ \operatorname{mean}*{j\in M_t}\log p*{\max,j}
],
]

[
z_i=[z_i,\ g].
]

---

# 7. Training objective для unmask policy

Берём training pair:

[
(X,s^\star).
]

Сэмплируем mask state:

[
x_t \sim q_t(x\mid s^\star),
]

то есть часть позиций native, часть mask.

Прогоняем frozen denoiser:

[
p_i^t(a)=D_\theta(a\mid x_t,X)_i.
]

Token CE для masked positions:

[
\ell_i^t =
-\log p_i^t(s_i^\star),
\quad i\in M_t.
]

## Objective A: soft oracle KL

Oracle distribution:

[
q_i^t =
\frac{\exp(-\ell_i^t/\tau)}
{\sum_{j\in M_t}\exp(-\ell_j^t/\tau)}.
]

Policy distribution:

[
\pi_\psi(i\mid x_t,X)
=====================

\frac{\exp(s_i^t)}
{\sum_{j\in M_t}\exp(s_j^t)}.
]

Loss:

[
\mathcal L_{\text{KL}}
======================

\operatorname{KL}(q^t\parallel \pi_\psi^t).
]

Это стабильнее всего для начала.

## Objective B: Adaptive Order Policy expected CE

[
\mathcal L_{\text{AOP}}
=======================

\sum_{i\in M_t}
\pi_\psi(i\mid x_t,X)\ell_i^t
-----------------------------

\alpha H(\pi_\psi).
]

Это ближе к Adaptive Order Policies: policy учится выбирать позиции с меньшим CE-loss. В статье именно идея такая: policy probabilities weighted by denoiser cross-entropy losses, а policy-only setting учит lightweight head поверх frozen denoiser. ([arXiv][2])

Я бы начал с KL-soft-oracle, потом прогнал AOP как ablation. Исследовательская честь спасена, нервы частично нет.

---

# 8. Сетка вариантов

Не надо запускать 90 вариантов. Надо сделать staged grid, иначе опять будет `results_final_final_GRID_BAD`.

## Stage 1: no-training baselines

| ID | Add score        | Remask                      | Источник                         |
| -- | ---------------- | --------------------------- | -------------------------------- |
| B0 | random           | no                          | vanilla MDM / pmpnndiff baseline |
| B1 | pmpnndiff purity | no                          | pmpnndiff                        |
| B2 | pmax             | no                          | MaskGIT / confidence heuristic   |
| B3 | margin           | no                          | AOP baselines                    |
| B4 | entropy-low      | no                          | AOP baselines                    |
| B5 | pmax             | R1 stored-confidence remask | P2/RDM-inspired                  |
| B6 | pmax             | R3 block-probe remask       | P2-inspired                      |

Goal: понять, remasking вообще даёт что-то поверх purity/pmax.

---

## Stage 2: learned scalar MLP

| ID | Score                | Features           | Objective | Remask         |
| -- | -------------------- | ------------------ | --------- | -------------- |
| L0 | MLP from scratch     | scalar             | KL        | no             |
| L1 | log p residual + MLP | scalar             | KL        | no             |
| L2 | log p residual + MLP | scalar + graph/CMA | KL        | no             |
| L3 | log p residual + MLP | scalar + graph/CMA | AOP       | no             |
| L4 | log p residual + MLP | scalar + graph/CMA | KL        | R1 stored      |
| L5 | log p residual + MLP | scalar + graph/CMA | KL        | R3 block-probe |

Главный comparison:

[
\text{L0 vs L1}
]

то есть нужен ли residual.

Мой прогноз: residual победит. From-scratch MLP будет храбро переобучаться на структурные приметы, как маленькая моделька, которой дали власть.

---

## Stage 3: hidden states

Только если Stage 2 не выглядит полностью мёртвым.

| ID | Score        | Hidden                    | Graph | Remask |
| -- | ------------ | ------------------------- | ----- | ------ |
| H0 | residual MLP | no                        | yes   | no     |
| H1 | residual MLP | last hidden projected 32d | no    | no     |
| H2 | residual MLP | last hidden projected 32d | yes   | no     |
| H3 | residual MLP | last hidden projected 64d | yes   | R1     |
| H4 | residual MLP | last hidden projected 64d | yes   | R3     |

Важно: hidden variant должен быть **per-residue**, не sequence-level. Тогда variable length решается padding mask-ом.

---

## Stage 4: learned keep-head

Только если remasking R1/R3 помогает.

| ID | Add policy   | Keep policy                          | Training states       |
| -- | ------------ | ------------------------------------ | --------------------- |
| K0 | residual MLP | stored confidence                    | none                  |
| K1 | residual MLP | BCE keep-head                        | synthetic corruptions |
| K2 | residual MLP | BCE keep-head                        | actual rollout states |
| K3 | residual MLP | BCE keep-head + block-probe features | actual rollout states |

Это уже не первый MVP.

---

## Stage 5: optional PAPL

Если frozen policy даёт gain:

| ID    | Denoiser                       | Policy                | Loss                  |
| ----- | ------------------------------ | --------------------- | --------------------- |
| PAPL0 | fine-tune last layers/adapters | pmax planner          | PAPL-like             |
| PAPL1 | fine-tune last layers/adapters | learned policy frozen | PAPL-like             |
| PAPL2 | fine-tune denoiser + policy    | learned policy        | AOP joint / PAPL-like |

PAPL repo показывает simplified loss:

[
\text{path_loss}
================

\exp(-\ell_i)_{\text{detach}}\ell_i
]

и общий loss:

[
\ell_i+\text{path_loss}.
]

Это почти one-line, но всё равно fine-tuning denoiser-а, так что не первым делом. ([GitHub][6])

---

# 9. Schedules

Нужны low-step regimes, потому что order-policy лучше всего видна там, где denoiser не получает бесконечно много шансов исправиться.

Запустить:

[
T\in{4,8,16,32}
]

или в pmpnndiff терминах stride / number of model calls:

[
\text{calls}\in{5,10,20}.
]

Target unmasked count:

[
n_t=\left\lfloor L\cdot \frac{t}{T}\right\rfloor.
]

Потом можно добавить cosine schedule:

[
n_t =
\left\lfloor
L\cdot \left(1-\cos\left(\frac{\pi t}{2T}\right)\right)
\right\rfloor.
]

Но сначала linear. Усложнять schedule до того, как score работает, — это древний способ спрятать отсутствие эффекта в гиперпараметрах.

---

# 10. Как именно работает sampling для residual MLP + remasking

Псевдоалгоритм:

```text
Input: backbone X, frozen pmpnndiff Dθ, policy Δψ, steps T
x = [MASK]^L
U = ∅

for t in 1..T:
    logits, hiddens = Dθ(x, X)
    probs = softmax(logits)

    y_i = argmax_a probs[i, a]  # or sample

    for i in masked positions M:
        features z_i = scalar/logit/graph/hidden features
        add_score_i = log pmax_i + λ tanh(Δψ(z_i))

    for i in unmasked positions U:
        keep_score_i = stored_generation_logp_i
        # or current-logit score if diagnostic says useful
        # or block-probe score in R3

    remask R = bottom keep_score among U, size remask_budget(t)
    keep = U \ R

    add_count = n_t - |keep|
    add A = top add_score among M, size add_count

    x[R] = MASK
    x[A] = y[A]
    store generation logp for A

return x
```

Remask budget:

[
r_t=
\left\lfloor
\rho(t)|U_t|
\right\rfloor.
]

Простой schedule:

[
\rho(t)=
\begin{cases}
\rho_{\max}, & t/T<0.7,\
0, & t/T\ge 0.7.
\end{cases}
]

Почему выключить remasking в конце: late remasking может разрушить почти готовую последовательность. P2 умеет умнее, но у нас pmpnndiff + маленькая голова, не будем изображать всевидящий оракул.

---

# 11. Диагностики перед hidden/remask-head

## 11.1. Are unmasked logits meaningful?

Сгенерировать partial rollout states. Для unmasked позиций посчитать:

[
c_i=\log p_i(x_i\mid x_t,X)
]

и label:

[
z_i=\mathbf 1[x_i=s_i^\star].
]

Проверить:

[
\operatorname{AUC}(c_i,z_i),
\quad
\operatorname{ECE},
\quad
\text{histograms correct vs incorrect}.
]

Если AUC плохой, current logits для keep нельзя использовать.

## 11.2. Does MLP generalize beyond pmax?

Для learned policy проверить не только final recovery, но и:

[
\operatorname{KL}(q_{\text{oracle}}\parallel \pi_\psi)
]

на val partial states.

И сравнить:

[
\pi_\psi \text{ vs pmax ordering}
]

по overlap top-k:

[
\frac{|TopK(\pi_\psi)\cap TopK(pmax)|}{K}.
]

Если overlap 0.95, голова просто выучила pmax. Это не катастрофа, но тогда надо показать, что graph/hiddens добавляют хоть что-то.

## 11.3. Does remasking actually fix wrong tokens?

Логировать:

[
\Pr[x_i\neq s_i^\star \mid i\in R_t]
]

и сравнить с base wrong-rate среди (U_t):

[
\Pr[x_i\neq s_i^\star \mid i\in U_t].
]

Если remasked positions не чаще wrong, remasking — декоративная катастрофа.

---

# 12. Метрики

pmpnndiff сам использует sequence recovery, designability via ESMFold RMSD, diversity и speed; они прямо пишут, что designability берут как main metric, потому что evidence для связи recovery с experimental success слабее. ([arXiv][1])

Для курсовой:

## Fast metrics на всём test subset

[
\text{Recovery}
===============

\frac1L\sum_i\mathbf 1[s_i=s_i^\star].
]

[
\text{Native NLL}
=================

-\frac1L\sum_i\log p_\theta(s_i^\star\mid x_t,X).
]

[
\text{Diversity}
================

1-\operatorname{mean}_{m<n}\operatorname{SeqID}(s_m,s_n).
]

[
\text{Runtime}
==============

\text{seconds/sample},
\quad
\text{model calls/sample}.
]

## Expensive metrics на subset

[
\operatorname{RMSD}(\operatorname{ESMFold}(s),X)
]

[
\operatorname{TM}(\operatorname{ESMFold}(s),X)
]

[
\operatorname{pLDDT}.
]

Брать subset, например 100–300 structures, 4–8 samples per structure. Не надо fold-ить всё подряд, если цель не проверить пределы терпения GPU.

---

# 13. Data regime

Начать с CATH train, но staged:

| Stage    | Train targets |  Val | Test | Зачем             |
| -------- | ------------: | ---: | ---: | ----------------- |
| smoke    |           200 |  100 |  100 | код жив           |
| small    |            1k |  200 |  200 | sanity            |
| medium   |            4k |  500 |  500 | основной курс     |
| full-ish |           16k | 1.5k | 1.8k | если всё работает |

Policy training дешёвый: один forward denoiser на masked state, loss по positions. Можно генерировать много mask states на один backbone:

[
N_{\text{states per protein}}\in{4,8,16}.
]

Масочные ratio:

[
r\sim U(0.1,0.9)
]

или match inference schedule:

[
r_t=1-\frac{t}{T}.
]

---

# 14. Что именно реализовать в pmpnndiff

## Step 1: wrapper around inference

Нужно заменить только order selection.

В pmpnndiff repo уже есть inference with purity sampling:

```bash
python experiments/inference_diff.py --sampling_type purity_sample
```

и pretrained ARM/discrete diffusion weights. ([GitHub][7])

Сделать новые `sampling_type`:

```text
random_sample
pmax_sample
margin_sample
entropy_sample
p2_pmax_stored_remask
p2_pmax_block_probe
learned_policy
learned_policy_remask
```

## Step 2: log logits/features

На каждом diffusion step сохранять:

```text
target_id
step
position
is_masked
is_unmasked
native_aa
current_aa
top1_aa
log_pmax
margin
entropy
degree
sasa
dssp
frontier
num_unmasked_neighbors
hidden_projection_optional
ce_native
```

Это позволит train policy offline, без перезапуска denoiser каждый раз. Человечество наконец изобрело cache; воспользуемся, пока не запретили.

## Step 3: train tiny policy

Формат:

```python
score = log_pmax + lambda_res * tanh(mlp(features))
```

Grid:

```text
lambda_res ∈ {0.1, 0.3, 0.5, 1.0}
tau_oracle ∈ {0.25, 0.5, 1.0}
objective ∈ {KL_soft_oracle, expected_CE}
features ∈ {scalar, scalar+graph, scalar+graph+CMA, +hidden}
```

Не запускать все сразу. Сначала:

```text
residual vs no residual
scalar vs scalar+graph
KL objective
no remask
```

---

# 15. Как работать с hidden states в деталях

## 15.1. Форма

Для каждого protein:

[
h\in \mathbb R^{L\times d}.
]

Variable (L) не мешает, потому что policy token-wise:

[
\Delta_i=\operatorname{MLP}([z_i,h_i]).
]

Batch:

[
h_{\text{pad}}\in \mathbb R^{B\times L_{\max}\times d},
]

[
\text{valid_mask}\in{0,1}^{B\times L_{\max}}.
]

Loss только по:

[
\text{valid_mask}=1
]

и, для unmask policy, только по currently masked positions.

## 15.2. Projection

Не пихать raw hidden размерности (d) в огромную голову.

[
\bar h_i=\operatorname{LayerNorm}(W h_i),
\quad W\in\mathbb R^{d_p\times d}
]

[
d_p\in{16,32,64}.
]

## 15.3. Какой hidden брать

Приоритет:

1. final node embedding before output projection;
2. penultimate node embedding;
3. concatenation/projection of encoder + decoder node embeddings;
4. если это сложно достать — не брать hidden на первом MVP.

## 15.4. Hidden для masked vs unmasked

Лучше иметь separate heads:

[
\Delta_\psi^{M}(z_i,h_i)
]

для masked positions,

[
K_\omega^{U}(z_i,h_i)
]

для unmasked keep/remask.

Не надо одной голове поручать обе задачи. Она маленькая, данные маленькие, и вообще у неё и так жизнь тяжёлая.

---

# 16. Как проверить, что remasking не ломает всё

Для каждого sampler-а логировать trajectories:

[
\text{wrong_rate}_t
===================

\frac1{|U_t|}
\sum_{i\in U_t}\mathbf 1[x_i\neq s_i^\star].
]

[
\text{remasked_wrong_rate}_t
============================

\frac1{|R_t|}
\sum_{i\in R_t}\mathbf 1[x_i\neq s_i^\star].
]

Хороший remasking должен иметь:

[
\text{remasked_wrong_rate}_t

>

\text{wrong_rate}_t.
]

Иначе он не исправляет ошибки, а просто устраивает хаос с греческой буквой (\rho).

---

# 17. Финальный минимальный план по шагам

## Шаг 1. Поднять pmpnndiff

Проверить:

* pretrained weights;
* original purity inference;
* CATH subset;
* recovery/designability pipeline.

Цель: воспроизвести хотя бы порядок величин.

---

## Шаг 2. Реализовать order baselines

Запустить:

```text
random
purity_sample
pmax
margin
entropy-low
```

На:

```text
T/calls ∈ {5, 10, 20}
samples_per_target ∈ {4, 8}
```

---

## Шаг 3. Реализовать P2-self remasking без обучения

Варианты:

```text
pmax + stored-confidence remask
pmax + block-probe remask
purity + stored-confidence remask
```

Grid:

```text
rho ∈ {0.02, 0.05, 0.10}
remask_until ∈ {0.5T, 0.7T, T}
```

---

## Шаг 4. Собрать offline training dataset для policy

Для каждого ((X,s^\star)):

```text
sample mask ratio
construct x_t
run denoiser
save logits, CE, features, optional hiddens
```

Labels:

[
\ell_i=-\log p_i(s_i^\star).
]

Soft oracle:

[
q_i\propto \exp(-\ell_i/\tau).
]

---

## Шаг 5. Train scalar residual MLP

Сравнить:

```text
MLP from scratch
log p residual + MLP
log p residual + MLP + graph/CMA features
```

Loss:

```text
KL soft oracle first
AOP expected CE second
```

---

## Шаг 6. Plug learned policy into sampler

Sampling variants:

```text
learned_policy_no_remask
learned_policy_stored_remask
learned_policy_block_probe_remask
```

---

## Шаг 7. Add hiddens

Только после scalar policy.

Сравнить:

```text
no hidden
hidden projection 16
hidden projection 32
hidden projection 64
```

Голова:

[
\log p_{\max}+\lambda\tanh\operatorname{MLP}([z_i,\bar h_i]).
]

---

## Шаг 8. Expensive validation

На subset:

```text
ESMFold RMSD / TM / pLDDT
diversity
runtime
```

---

## Шаг 9. Optional learned keep-head

Если remasking помогает, но R1/R3 грубые:

* собрать rollout states;
* train BCE keep-head;
* сравнить с stored-confidence и block-probe.

---

## Шаг 10. Optional PAPL

Если learned policy стабильно лучше purity:

* fine-tune denoiser/adapters;
* PAPL-like loss;
* compare same sampler before/after fine-tuning.

---

# 18. Что должно стать главным claim-ом

Не:

[
\text{“мы придумали order learning для inverse folding”}
]

потому что pmpnndiff уже purity order, а рядом куча masked diffusion order literature.

А:

[
\boxed{
\text{A tiny structure-aware residual policy over frozen pmpnndiff improves low-step inverse-folding diffusion over purity/pmax, and P2-style remasking can reduce early error accumulation.}
}
]

Если результат слабый, claim меняется на честный:

[
\boxed{
\text{For pmpnndiff, most attainable order signal is already captured by purity/pmax; learned scalar/hidden policies mainly distill confidence, while remasking only helps under carefully controlled keep scoring.}
}
]

Это тоже нормальная курсовая. Не каждая работа обязана спасать белковый дизайн; иногда достаточно не соврать и не сжечь GPU ради p-value, который потом стыдно показывать даже matplotlib.

[1]: https://arxiv.org/html/2312.02447v1 "Fast non-autoregressive inverse folding with discrete diffusion"
[2]: https://arxiv.org/html/2606.00295v1 "Adaptive Order Policies for Masked Diffusion"
[3]: https://arxiv.org/html/2502.03540v5 "Path Planning for Diffusion Language Model Sampling"
[4]: https://openreview.net/forum?id=YUh1Ly9Cbw "Demystifying MaskGIT Sampler and Beyond: Adaptive Order Selection in Masked Diffusion | OpenReview"
[5]: https://arxiv.org/html/2509.23405v3 "Planner Aware Path Learning in Diffusion Language Models Training"
[6]: https://github.com/pengzhangzhi/PAPL "GitHub - pengzhangzhi/PAPL: Minimal PyTorch implementation of Planner Aware Path Learning (PAPL) for diffusion language models, from our ICLR 2026 paper. · GitHub"
[7]: https://github.com/johnyang101/pmpnndiff "GitHub - johnyang101/pmpnndiff: Repository for Fast Non-autoregressive Inverse Folding with Discrete Diffusion · GitHub"
