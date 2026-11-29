# Mathematical foundations

Notation: best bid and ask $P^b, P^a$ with sizes $q^b, q^a$; mid $M=(P^a+P^b)/2$; tick 0.01.

## Order flow imbalance

Between consecutive book states, the contribution of one level is

$$e_n = q^b_n 1\{P^b_n \ge P^b_{n-1}\} - q^b_{n-1} 1\{P^b_n \le P^b_{n-1}\}
      - q^a_n 1\{P^a_n \le P^a_{n-1}\} + q^a_{n-1} 1\{P^a_n \ge P^a_{n-1}\}.$$

If the bid price is unchanged both bid indicators fire and the term is the change in size. If it
rises, the whole new queue is added demand; if it falls, the whole old queue is lost demand. In a
stylised book where every level holds $D$ shares, a net flow of $D$ moves the price one tick, so

$$\Delta M = \frac{\text{OFI}}{2D}\ \text{ticks},$$

linear with slope inversely proportional to depth. The regression $\Delta M_k=\beta\,\text{OFI}_k+\epsilon_k$
tests the first claim and $\log\hat\beta_i = c - \lambda\log D_i$ with $\lambda\approx 1$ the second.
This is a contemporaneous relation: it explains price moves with the flow that caused them, and says
nothing by itself about the next interval.

## Queue imbalance and the microprice

$I=(q^b-q^a)/(q^b+q^a)$. Model the two queues as independent symmetric random walks; the mid moves up
when the ask queue empties first. In the diffusion limit the probability of that is
$\tfrac{2}{\pi}\arctan(q^b/q^a)$-shaped for uncorrelated queues, increasing in $I$ and equal to
$1/2$ at $I=0$. Gould and Bonart fit $P(\text{up})=1/(1+e^{-(\alpha+\beta I)})$, which has the same
shape over the range that occurs. The microprice $P^b+\tfrac{q^b}{q^b+q^a}(P^a-P^b)$ differs from the mid by
$\tfrac12 I (P^a-P^b)$, the `micro_dev` feature.

## Linear models

Ridge: minimising $\|y-Xb\|^2+\lambda\|b\|^2$ gives $b=(X'X+\lambda I)^{-1}X'y$. With
$X'X=Q\Lambda Q'$, $b=Q(\Lambda+\lambda)^{-1}Q'X'y$: the coefficient along each principal direction
shrinks by $\Lambda_j/(\Lambda_j+\lambda)$. One eigendecomposition serves the whole penalty grid.

Lasso: coordinate $j$ of the minimiser of $\tfrac1{2n}\|y-Xb\|^2+\lambda\|b\|_1$ given the rest is
$S(\rho_j,\lambda)/d_j$ with $\rho_j=\tfrac1n x_j'(y-X_{-j}b_{-j})$, $d_j=\tfrac1n x_j'x_j$ and
$S$ the soft threshold. Optimality: $|\tfrac1n x_j'(y-Xb)|\le\lambda$, with equality and the sign of
$b_j$ where $b_j\ne0$. The tests check exactly that.

Logistic: Newton's method on the penalised log-likelihood, step $(X'WX+\lambda)^{-1}(X'(y-p)-\lambda b)$,
$W=\mathrm{diag}(p(1-p))$, with step halving.

## Standard errors under dependence

OLS: $\widehat{\mathrm{Var}}(b)=(X'X)^{-1}S(X'X)^{-1}$. Newey-West uses
$S=\Gamma_0+\sum_{l=1}^{L}(1-\tfrac{l}{L+1})(\Gamma_l+\Gamma_l')$, $\Gamma_l=\sum_t g_tg_{t-l}'$,
$g_t=x_te_t$. The Bartlett weights keep $S$ positive semi-definite.

Block bootstrap: overlapping labels of length $h$ are dependent up to lag $h$. Resampling blocks of
60 s in runs of two, with all symbols inside a block, keeps that dependence and the cross-section's.
Any statistic that is a function of sums (IC, $R^2$, mean loss difference, P&L) needs only per-block
sums $s_b$; a draw is $f(\sum_{b\in B^*}s_b)$. Intervals are percentile intervals; p-values recentre
the draws on the estimate. Caveat: with 47 blocks the percentile interval is itself approximate.

## Multiplicity

Holm: sort p-values, compare $p_{(k)}$ with $\alpha/(m-k+1)$, stop at the first failure. Valid under any
dependence: let $k$ be the first true null in sorted order; a false rejection needs
$p_{(k)}\le\alpha/m_0$, and the union bound over the $m_0$ true nulls gives at most $\alpha$.
Benjamini-Hochberg controls the expected false share instead. Max-T step-down uses the bootstrap
distribution of $\max_k (\bar X^*_k-\bar X_k)/s_k$, so correlated strategies are not charged as
independent ones.

## Kalman filter

$y_t=x_t+e_t$, $x_t=x_{t-1}+w_t$ with variances $r$ and $q$. Predict $p\leftarrow p+q$; gain
$k=p/(p+r)$; update $x\leftarrow x+k(y-x)$, $p\leftarrow(1-k)p$. The prior variance converges to the
root of $p^2-qp-qr=0$, $p=\tfrac q2+\sqrt{\tfrac{q^2}4+qr}$, so in steady state this is exponential
smoothing with weight $p/(p+r)$. $(q,r)$ are fit by the likelihood of the innovations.

## Volatility

EWMA $v_{t+1}=\lambda v_t+(1-\lambda)r_t^2$; GARCH(1,1) $v_{t+1}=\omega+\alpha r_t^2+\beta v_t$ by Gaussian
quasi-likelihood. Forecasts are compared with QLIKE $\log v+r^2/v$, whose ranking is unaffected by
noise in $r^2$ as a proxy for variance. Under $p=x+$ noise, realised variance on a grid of $n$ points is biased by $2n\,\mathrm{Var}(e)$;
the two-scale estimator averages subsampled grids and subtracts $\tfrac{\bar n}{n}$ of the finest-grid value.

## Heteroscedastic network and latency conditioning

For each horizon the network gives $\mu(x,L)$ and $\log v(x,L)$. Gaussian NLL
$\tfrac12\log v+\tfrac{(y-\mu)^2}{2v}$ has gradient in $\mu$ proportional to $1/v$: rows it calls noisy
stop teaching the mean. $\beta$-NLL multiplies by a detached $v^\beta$, interpolating between NLL
($\beta=0$) and squared error ($\beta=1$); $\beta=\tfrac12$ here. The weighted value is not a proper score,
so epochs are selected on the plain NLL. (An earlier version did not, and a test on synthetic
variances caught it.)

Latency enters through $\phi(L)=\log_{10}(1+L/10\mu s)/5$ and its square, mapped to a scale and shift of
the first hidden layer. With an ensemble of $M$ members, total variance is
$\tfrac1M\sum v_m+\mathrm{Var}_m(\mu_m)$: aleatoric plus a crude epistemic term.

## Trading policy

At each decision choose lots $q'$ to maximise

$$U(q')=q'\tilde\mu-c\,m\cdot\text{opened}(q,q')-\gamma\sigma^2q'^2,\qquad
\tilde\mu=\mathrm{sign}(\mu)\max(|\mu|-\kappa u,0),$$

with round-trip cost $c=2(\text{half-spread}+\text{fee})$ charged on lots that open or extend a position.
Closing is free in this accounting because its cost was charged on entry. Policy 1 sets $m=\kappa=\gamma=0$ with a
threshold on $|\mu|$, policy 2 sets $m>0$, policy 3 uses everything and reads $\mu$ at its own latency. With
$m=0$ the optimum is $\tilde\mu/(2\gamma\sigma^2)$, rounded and capped.

## Avellaneda-Stoikov

$dS=\sigma dW$; fills at distance $\delta$ arrive at rate $Ae^{-k\delta}$; maximise
$E[-e^{-\gamma(X_T+q_TS_T)}]$. Try $u=-e^{-\gamma(x+qs+\theta(t,q))}$. The HJB equation becomes

$$\partial_t\theta-\tfrac12\gamma\sigma^2q^2
+\sum_{\pm}\max_\delta\frac{Ae^{-k\delta}}{\gamma}\Big(1-e^{-\gamma(\delta+\theta(q\pm1)-\theta(q))}\Big)=0.$$

First order condition: $\delta^*=\theta(q)-\theta(q\pm1)+\tfrac1\gamma\log(1+\tfrac\gamma k)$.

*Approximate solution.* Expanding $\theta$ to second order in $q$ and linearising the arrival terms gives
the indifference price $r=s-q\gamma\sigma^2(T-t)$ and total spread
$\gamma\sigma^2(T-t)+\tfrac2\gamma\log(1+\tfrac\gamma k)$.

*Exact solution* (Guéant, Lehalle, Fernandez-Tapia). Put $\theta=\tfrac1k\log v$. Substituting
$\delta^*$, each arrival term is $\tfrac{A}{k+\gamma}e^{-k\delta^*}$, which is linear in
$v_{q\pm1}/v_q$, and the equation becomes linear:

$$\dot v_q=\alpha q^2v_q-\eta(v_{q-1}+v_{q+1}),\quad \alpha=\tfrac{k\gamma\sigma^2}2,\quad
\eta=A\big(1+\tfrac\gamma k\big)^{-(1+k/\gamma)},\quad v_q(T)=1,$$

so $v(t)=e^{-M(T-t)}\mathbf 1$ with $M$ tridiagonal. The test differentiates this numerically, puts it back in
the equation, and checks the quotes against a grid search of the Hamiltonian. The approximation is a
small-time expansion: at $\tau=1,\gamma=0.1,q=5$ it bids 2.85 from mid where the exact answer is 0.93.

## Covariance

$S$ has the right eigenvectors only on average; its eigenvalues spread over
$[(1-\sqrt{p/n})^2,(1+\sqrt{p/n})^2]$ even for identity covariance, and minimum variance loads on the
spuriously small ones. Ledoit-Wolf: minimise $E\|\rho\mu I+(1-\rho)S-\Sigma\|_F^2$ over $\rho$; with
$\alpha^2=\|\Sigma-\mu I\|^2$, $\beta^2=E\|S-\Sigma\|^2$, $\delta^2=E\|S-\mu I\|^2=\alpha^2+\beta^2$ the solution is
$\rho=\beta^2/\delta^2$, and $\beta^2$ is estimated from fourth moments.

## Portfolios

Unconstrained: $w=\tfrac1\gamma\Sigma^{-1}\mu$. With a budget, the multiplier of $1'w=b$ is
$\nu=(1'\Sigma^{-1}\mu-\gamma b)/(1'\Sigma^{-1}1)$. With costs $c'|w-w_0|$ the first-order condition is
$\mu-\gamma\Sigma w\in c\,\partial|w-w_0|$: an asset trades only if its marginal value at $w_0$ exceeds $c$,
which is the no-trade region. ADMM splits $z=w-w_0$: a ridge solve for $w$, a soft threshold for $z$, a running
sum of residuals. $|\Delta|^{3/2}$ is the integral of square-root impact.

## VaR and CVaR

$\mathrm{CVaR}_\alpha=\min_z\, z+\tfrac1{1-\alpha}E(L-z)^+$: the derivative in $z$ is
$1-P(L>z)/(1-\alpha)$, zero at the quantile. The objective is jointly convex in $(w,z)$, so
minimum CVaR is a linear program. Kupiec tests the breach count, Christoffersen whether breaches
cluster. Stress: given shocks to assets $K$, the rest move by $\Sigma_{\cdot K}\Sigma_{KK}^{-1}s_K$.
