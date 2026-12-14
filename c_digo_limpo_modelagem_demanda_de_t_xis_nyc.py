# 1. Carregamento e Agregação dos Dados (NYC TLC + NOAA)

# 1.1 Leitura e agregação mês a mês dos dados de corridas (NYC TLC, Jan-Jul 2025)
import gc
import numpy as np
import pandas as pd

meses = range(1, 8)
agregados = []

for mes in meses:
    url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-{mes:02d}.parquet"

    df_mes = pd.read_parquet(url, columns=["tpep_pickup_datetime", "PULocationID"])

    dt = pd.to_datetime(df_mes["tpep_pickup_datetime"])
    mask_valido = (dt >= "2025-01-01") & (dt < "2025-08-01")
    df_mes = df_mes.loc[mask_valido].copy()

    df_mes["janela_hora"] = dt.loc[mask_valido].dt.floor("h")

    agg_mes = (
        df_mes.groupby(["PULocationID", "janela_hora"], as_index=False)
        .size()
        .rename(columns={"size": "volume_pedidos"})
    )
    agregados.append(agg_mes)

    print(f"Mês {mes:02d} processado: {len(df_mes):,} corridas -> {len(agg_mes):,} células")
    del df_mes, dt
    gc.collect()

df_agg = (
    pd.concat(agregados, ignore_index=True)
    .groupby(["PULocationID", "janela_hora"], as_index=False)["volume_pedidos"]
    .sum()
)

print(f"\nTotal de corridas na base completa: {df_agg['volume_pedidos'].sum():,}")


# 1.2 Carregamento dos boletins meteorológicos horários (NOAA ISD - Central Park)
url_noaa_2025 = "https://noaa-global-hourly-pds.s3.amazonaws.com/2025/72505394728.csv"

df_noaa = pd.read_csv(
    url_noaa_2025,
    usecols=["DATE", "REPORT_TYPE", "TMP", "AA1"],
    low_memory=False,
)
df_noaa.head()


# 1.3 Limpeza e padronização dos dados climáticos (NOAA -> horário local de NYC)
df_noaa["REPORT_TYPE"] = df_noaa["REPORT_TYPE"].str.strip()
df_noaa_limpo = df_noaa[df_noaa["REPORT_TYPE"].isin(["FM-15", "FM-16"])].copy()

df_noaa_limpo["janela_hora"] = (
    pd.to_datetime(df_noaa_limpo["DATE"], utc=True)
    .dt.tz_convert("America/New_York")
    .dt.tz_localize(None)
    .dt.floor("h")
)
df_noaa_limpo = df_noaa_limpo[df_noaa_limpo["janela_hora"].dt.year == 2025]

tmp_raw = pd.to_numeric(df_noaa_limpo["TMP"].str.split(",", expand=True)[0], errors="coerce")
df_noaa_limpo["temperatura_c"] = np.where(tmp_raw == 9999, np.nan, tmp_raw / 10.0)

aa1 = df_noaa_limpo["AA1"].str.split(",", expand=True)
horas_medicao = pd.to_numeric(aa1[0], errors="coerce")
precip_raw = pd.to_numeric(aa1[1], errors="coerce")

df_noaa_limpo["precipitacao_mm"] = np.where(
    (horas_medicao == 1) & (precip_raw != 9999),
    precip_raw / 10.0,
    0.0,
)

df_clima = (
    df_noaa_limpo.groupby("janela_hora", as_index=False)
    .agg(
        temperatura_c=("temperatura_c", "mean"),
        precipitacao_mm=("precipitacao_mm", "max"),
    )
)

df_clima.head()


# 1.4 Construção do painel completo (Zona x Hora) com preenchimento de zeros
todas_horas = pd.date_range("2025-01-01 00:00:00", "2025-07-31 23:00:00", freq="h")
todas_zonas = np.sort(df_agg["PULocationID"].unique())

grid = pd.MultiIndex.from_product(
    [todas_zonas, todas_horas],
    names=["PULocationID", "janela_hora"],
).to_frame(index=False)

df_modelo = grid.merge(df_agg, on=["PULocationID", "janela_hora"], how="left")
df_modelo["volume_pedidos"] = df_modelo["volume_pedidos"].fillna(0).astype("int32")

df_modelo = df_modelo.merge(df_clima, on="janela_hora", how="inner")

df_modelo["hora"] = df_modelo["janela_hora"].dt.hour
df_modelo["fim_de_semana"] = (df_modelo["janela_hora"].dt.dayofweek >= 5).astype("int8")

print(f"df_modelo pronto: {len(df_modelo):,} linhas | Zeros: {(df_modelo['volume_pedidos'] == 0).mean()*100:.2f}%")


# 2. Análise Exploratória e Divisão Temporal (Treino / Teste)

# 2.1 Distribuição empírica da variável resposta (escala logarítmica no eixo Y)
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))
sns.histplot(data=df_modelo, x="volume_pedidos", bins=30, log_scale=(False, True))

plt.title("Histograma do Volume Horário de Corridas por Zona")
plt.xlabel("Volume de Pedidos")
plt.ylabel("Frequência (Escala Log)")
plt.show()


# 2.2 Enriquecimento espacial (Borough) e divisão temporal (out-of-time)
url_zones = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
df_zones = pd.read_csv(url_zones)[["LocationID", "Borough"]]

df_mod = df_modelo.merge(df_zones, left_on="PULocationID", right_on="LocationID", how="left")
df_mod["Borough"] = df_mod["Borough"].fillna("Unknown")

df_mod["teve_demanda"] = (df_mod["volume_pedidos"] > 0).astype(int)

treino = df_mod[df_mod["janela_hora"] < "2025-07-01"].copy()
teste  = df_mod[df_mod["janela_hora"] >= "2025-07-01"].copy()

print(f"Treino: {len(treino):,} linhas ({treino['teve_demanda'].mean()*100:.2f}% positivos)")
print(f"Teste:  {len(teste):,} linhas ({teste['teve_demanda'].mean()*100:.2f}% positivos)")


# 3. Ajuste dos Modelos (OLS, Poisson, Hurdle-Poisson e Hurdle-NB)

# 3.1 Construção das matrizes de desenho (patsy)
import patsy
import statsmodels.api as sm
from statsmodels.discrete.truncated_model import (
    TruncatedLFPoisson,
    TruncatedLFNegativeBinomialP,
)
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import chi2

formula_rhs = "temperatura_c + precipitacao_mm + fim_de_semana + C(hora) + C(Borough)"

y_tr, X_tr = patsy.dmatrices(f"volume_pedidos ~ {formula_rhs}", data=treino, return_type="dataframe")
y_te, X_te = patsy.dmatrices(f"volume_pedidos ~ {formula_rhs}", data=teste, return_type="dataframe")

y_tr = y_tr.squeeze()
y_te = y_te.squeeze()
n_tr = len(y_tr)


# 3.2 Modelo 1: OLS (Benchmark linear clássico)
res_ols = sm.OLS(y_tr, X_tr).fit()
pred_ols = res_ols.predict(X_te)


# 3.3 Modelo 2: Poisson Tradicional (GLM com ligação logarítmica)
res_pois = sm.GLM(y_tr, X_tr, family=sm.families.Poisson()).fit()
pred_pois = res_pois.predict(X_te)


# 3.4 Modelo 3: Hurdle-Poisson (Etapa 1: Logit + Etapa 2: ZTP)
y_bin_tr = (y_tr > 0).astype(int)
res_logit = sm.Logit(y_bin_tr, X_tr).fit(disp=False)

mask_pos = y_tr > 0
res_ztp = TruncatedLFPoisson(y_tr[mask_pos], X_tr[mask_pos], truncation=0).fit(
    method="bfgs", maxiter=200, disp=False
)

p_pos_te = res_logit.predict(X_te)
lam_te = np.exp(X_te @ res_ztp.params)
mu_pos_te = lam_te / (1.0 - np.exp(-lam_te))
pred_hurdle = p_pos_te * mu_pos_te

y_pos = y_tr[mask_pos]
print(f"Positivos (Y > 0) -> Média: {y_pos.mean():.2f} | Variância: {y_pos.var():.2f}")


# 3.5 Modelo 4: Hurdle-NB (Etapa 1: Logit + Etapa 2: ZTNB com parametrização NB2)
res_nb_init = sm.NegativeBinomial(y_tr[mask_pos], X_tr[mask_pos]).fit(
    method="bfgs", maxiter=200, disp=False
)
start_nb = res_nb_init.params.values
print(f"Chute inicial (NB padrão) -> alpha: {start_nb[-1]:.4f}")

res_ztnb_pol = TruncatedLFNegativeBinomialP(
    y_tr[mask_pos],
    X_tr[mask_pos],
    truncation=0,
    p=2,
).fit(
    start_params=start_nb,
    method="bfgs",
    maxiter=300,
    disp=False,
)

beta_nb_pol = res_ztnb_pol.params.iloc[:-1]
alpha_nb_pol = res_ztnb_pol.params.iloc[-1]

mu_te_pol = np.exp(X_te @ beta_nb_pol)
p0_nb_te_pol = (1.0 + alpha_nb_pol * mu_te_pol) ** (-1.0 / alpha_nb_pol)
mu_pos_nb_te_pol = mu_te_pol / (1.0 - p0_nb_te_pol)
pred_hurdle_nb_pol = p_pos_te * mu_pos_nb_te_pol

print(f"ZTNB convergiu: {res_ztnb_pol.mle_retvals['converged']} | alpha: {alpha_nb_pol:.4f}")
print(f"LogLik ZTNB: {res_ztnb_pol.llf:.2f}")
print(f"Erros-padrão NaN: {res_ztnb_pol.bse.isna().sum()} | Maior erro-padrão: {res_ztnb_pol.bse.max():.6f}")


# 4. Resultados Finais: Comparação de Modelos e Efeitos (OR e IRR)

# 4.1 Função auxiliar para extração de Odds Ratios (Etapa 1) e IRRs (Etapa 2)
def montar_tabela_efeitos(modelo, nome_efeito="OR", excluir_ultimo=False):
    params = modelo.params.iloc[:-1] if excluir_ultimo else modelo.params
    conf = modelo.conf_int().iloc[:-1] if excluir_ultimo else modelo.conf_int()
    pvals = modelo.pvalues.iloc[:-1] if excluir_ultimo else modelo.pvalues

    return pd.DataFrame({
        "Variavel": params.index,
        "Coef": params.values,
        nome_efeito: np.exp(params.values),
        "IC_95_Inf": np.exp(conf[0].values),
        "IC_95_Sup": np.exp(conf[1].values),
        "p_valor": pvals.values,
    })

tabela_or = montar_tabela_efeitos(res_logit, nome_efeito="OR", excluir_ultimo=False)
filtro_or = ~tabela_or["Variavel"].str.startswith("C(hora)")

print("=== ETAPA 1: LOGIT (ODDS RATIO) ===")
print(tabela_or[filtro_or].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# 4.2 Tabela Comparativa Final (OLS, Poisson, Hurdle-Poisson e Hurdle-NB)
print("Erros-padrão NaN:", res_ztnb_pol.bse.isna().sum())
print("Maior erro-padrão:", res_ztnb_pol.bse.max())

ll_hurdle = res_logit.llf + res_ztp.llf
k_hurdle = len(res_logit.params) + len(res_ztp.params)
aic_hurdle = 2 * k_hurdle - 2 * ll_hurdle
bic_hurdle = k_hurdle * np.log(n_tr) - 2 * ll_hurdle

ll_hnb = res_logit.llf + res_ztnb_pol.llf
k_hnb = len(res_logit.params) + len(res_ztnb_pol.params)
aic_hnb = 2 * k_hnb - 2 * ll_hnb
bic_hnb = k_hnb * np.log(n_tr) - 2 * ll_hnb

rmse_hnb_pol = np.sqrt(mean_squared_error(y_te, pred_hurdle_nb_pol))
mae_hnb_pol = mean_absolute_error(y_te, pred_hurdle_nb_pol)

comparacao = pd.DataFrame({
    "Modelo": [
        "OLS",
        "Poisson",
        "Hurdle (Logit + ZTP)",
        "Hurdle-NB (Logit + ZTNB)",
    ],
    "LogLik": [res_ols.llf, res_pois.llf, ll_hurdle, ll_hnb],
    "AIC": [res_ols.aic, res_pois.aic, aic_hurdle, aic_hnb],
    "BIC": [res_ols.bic, res_pois.bic_llf, bic_hurdle, bic_hnb],
    "RMSE_Teste": [
        np.sqrt(mean_squared_error(y_te, pred_ols)),
        np.sqrt(mean_squared_error(y_te, pred_pois)),
        np.sqrt(mean_squared_error(y_te, pred_hurdle)),
        rmse_hnb_pol,
    ],
    "MAE_Teste": [
        mean_absolute_error(y_te, pred_ols),
        mean_absolute_error(y_te, pred_pois),
        mean_absolute_error(y_te, pred_hurdle),
        mae_hnb_pol,
    ],
})

print("\n=== TABELA COMPARATIVA FINAL ===")
print(comparacao.to_string(index=False))

rmse_baseline = np.sqrt(mean_squared_error(y_te, np.full_like(y_te, y_tr.mean(), dtype=float)))
mae_baseline = mean_absolute_error(y_te, np.full_like(y_te, y_tr.mean(), dtype=float))

print(f"\nBaseline (média) -> RMSE: {rmse_baseline:.4f} | MAE: {mae_baseline:.4f}")
print(f"Redução no RMSE (Hurdle-NB): {(1 - rmse_hnb_pol / rmse_baseline) * 100:.1f}%")
print(f"Redução no MAE  (Hurdle-NB): {(1 - mae_hnb_pol / mae_baseline) * 100:.1f}%")


# 4.3 Etapa 2: ZTNB Convergida -> Incidence Rate Ratio (IRR)
tabela_irr_pol = montar_tabela_efeitos(res_ztnb_pol, nome_efeito="IRR", excluir_ultimo=True)
filtro_irr = ~tabela_irr_pol["Variavel"].str.startswith("C(hora)")

print("\n=== ETAPA 2: ZTNB CONVERGIDA (IRR) ===")
print(tabela_irr_pol[filtro_irr].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# 5. Diagnóstico de Ajuste: Desvio (Deviance) e Resíduos Quantílicos Randomizados (RQR)

# 5.1 Avaliação por Desvio (Deviance = 2 * [ll_saturada - ll_modelo])
from scipy.stats import poisson, nbinom
from scipy.optimize import brentq

def ll_saturada_ztp(y_pos):
    vals, counts = np.unique(y_pos, return_counts=True)
    ll_sat = 0.0
    for v, c in zip(vals, counts):
        if v == 1:
            continue
        lam_hat = brentq(lambda l: l / (1.0 - np.exp(-l)) - v, 1e-9, v + 1.0)
        ll_v = poisson.logpmf(v, lam_hat) - np.log1p(-np.exp(-lam_hat))
        ll_sat += c * ll_v
    return ll_sat

def ll_saturada_ztnb(y_pos, alpha):
    vals, counts = np.unique(y_pos, return_counts=True)
    r = 1.0 / alpha
    ll_sat = 0.0
    for v, c in zip(vals, counts):
        if v == 1:
            continue
        def eq(m):
            p0 = (1.0 + alpha * m) ** (-r)
            return m / (1.0 - p0) - v
        mu_hat = brentq(eq, 1e-9, v + 1.0)
        p0_hat = (1.0 + alpha * mu_hat) ** (-r)
        prob_hat = r / (r + mu_hat)
        ll_v = nbinom.logpmf(v, r, prob_hat) - np.log1p(-p0_hat)
        ll_sat += c * ll_v
    return ll_sat

y_pos_tr = y_tr[mask_pos].values
n_obs = len(y_tr)

dev_pois  = res_pois.deviance
dev_hpois = 2.0 * (ll_saturada_ztp(y_pos_tr) - (res_logit.llf + res_ztp.llf))
dev_hnb   = 2.0 * (ll_saturada_ztnb(y_pos_tr, alpha_nb_pol) - (res_logit.llf + res_ztnb_pol.llf))

gl_pois  = n_obs - len(res_pois.params)
gl_hpois = n_obs - (len(res_logit.params) + len(res_ztp.params))
gl_hnb   = n_obs - (len(res_logit.params) + len(res_ztnb_pol.params))

tabela_desvio = pd.DataFrame({
    "Modelo": ["Poisson", "Hurdle-Poisson (Logit + ZTP)", "Hurdle-NB (Logit + ZTNB)"],
    "Deviance": [dev_pois, dev_hpois, dev_hnb],
    "GL_Residuais": [gl_pois, gl_hpois, gl_hnb],
    "Deviance / GL": [dev_pois / gl_pois, dev_hpois / gl_hpois, dev_hnb / gl_hnb],
    "LogLik_Treino": [res_pois.llf, res_logit.llf + res_ztp.llf, res_logit.llf + res_ztnb_pol.llf],
})

print("=== AVALIAÇÃO POR DESVIO (TREINO) ===")
print(tabela_desvio.to_string(index=False))


# 5.2 Resíduos Quantílicos Normalizados e Randomizados (Dunn & Smyth, 1996)
from scipy.stats import norm, skew, kurtosis

rng = np.random.default_rng(42)

def rqr_poisson(y, mu):
    y = np.asarray(y, dtype=int)
    mu = np.asarray(mu, dtype=float)
    a = poisson.cdf(y - 1, mu)
    b = poisson.cdf(y, mu)

    mask_cauda = b > 0.5
    r = np.empty_like(mu, dtype=float)

    u_esq = rng.uniform(a[~mask_cauda], b[~mask_cauda])
    r[~mask_cauda] = norm.ppf(np.clip(u_esq, 1e-15, 1.0 - 1e-15))

    sa = poisson.sf(y[mask_cauda], mu[mask_cauda])
    sb = poisson.sf(y[mask_cauda] - 1, mu[mask_cauda])
    v_dir = rng.uniform(sa, sb)
    r[mask_cauda] = norm.isf(np.clip(v_dir, 1e-15, 1.0 - 1e-15))
    return r

def rqr_hurdle(y, p_pos, dist="poisson", param=None, alpha=None):
    y = np.asarray(y, dtype=int)
    p_pos = np.clip(np.asarray(p_pos, dtype=float), 1e-15, 1.0 - 1e-15)
    p_zero = 1.0 - p_pos
    r = np.empty_like(p_pos, dtype=float)

    m0 = (y == 0)
    u0 = rng.uniform(0.0, p_zero[m0])
    r[m0] = norm.ppf(np.clip(u0, 1e-15, 1.0 - 1e-15))

    mp = ~m0
    yp, pp, pz = y[mp], p_pos[mp], p_zero[mp]

    if dist == "poisson":
        lam = np.asarray(param, dtype=float)[mp]
        p0_base = np.exp(-lam)
        F_y, F_ym1 = poisson.cdf(yp, lam), poisson.cdf(yp - 1, lam)
        S_y, S_ym1 = poisson.sf(yp, lam), poisson.sf(yp - 1, lam)
    else:
        mu = np.asarray(param, dtype=float)[mp]
        n_nb = 1.0 / alpha
        prob_nb = n_nb / (n_nb + mu)
        p0_base = (1.0 + alpha * mu) ** (-n_nb)
        F_y, F_ym1 = nbinom.cdf(yp, n_nb, prob_nb), nbinom.cdf(yp - 1, n_nb, prob_nb)
        S_y, S_ym1 = nbinom.sf(yp, n_nb, prob_nb), nbinom.sf(yp - 1, n_nb, prob_nb)

    denom = np.clip(1.0 - p0_base, 1e-15, 1.0)

    a_pos = pz + pp * np.clip((F_ym1 - p0_base) / denom, 0.0, 1.0)
    b_pos = pz + pp * np.clip((F_y   - p0_base) / denom, 0.0, 1.0)
    sa_pos = pp * np.clip(S_y / denom, 0.0, 1.0)
    sb_pos = pp * np.clip(S_ym1 / denom, 0.0, 1.0)

    mask_cauda = b_pos > 0.5
    r_pos = np.empty(mp.sum(), dtype=float)

    u_esq = rng.uniform(a_pos[~mask_cauda], b_pos[~mask_cauda])
    r_pos[~mask_cauda] = norm.ppf(np.clip(u_esq, 1e-15, 1.0 - 1e-15))

    v_dir = rng.uniform(sa_pos[mask_cauda], sb_pos[mask_cauda])
    r_pos[mask_cauda] = norm.isf(np.clip(v_dir, 1e-15, 1.0 - 1e-15))

    r[mp] = r_pos
    return r

res_q_pois  = rqr_poisson(y_te, pred_pois)
res_q_hpois = rqr_hurdle(y_te, p_pos_te, dist="poisson", param=lam_te)
res_q_hnb   = rqr_hurdle(y_te, p_pos_te, dist="nb", param=mu_te_pol, alpha=alpha_nb_pol)

modelos_res = [
    ("Poisson", res_q_pois, pred_pois),
    ("Hurdle-Poisson (Logit + ZTP)", res_q_hpois, pred_hurdle),
    ("Hurdle-NB (Logit + ZTNB)", res_q_hnb, pred_hurdle_nb_pol),
]

resumo_rqr = [
    {
        "Modelo": nome,
        "Média (ideal=0)": np.mean(r),
        "Desvio-Padrão (ideal=1)": np.std(r),
        "Assimetria (ideal=0)": skew(r),
        "Curtose_Excesso (ideal=0)": kurtosis(r),
        "% fora de [-1.96, 1.96] (ideal=5%)": np.mean(np.abs(r) > 1.96) * 100,
    }
    for nome, r, _ in modelos_res
]

print("=== DIAGNÓSTICO DOS RESÍDUOS QUANTÍLICOS (TESTE) ===")
print(pd.DataFrame(resumo_rqr).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# 5.3 Painel gráfico: Q-Q Plot Normal (cima) e Resíduos vs. Ajustados (baixo)
idx_plot = rng.choice(len(y_te), size=min(30000, len(y_te)), replace=False)

fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=120)

for col, (nome, r, pred) in enumerate(modelos_res):
    r_sub = r[idx_plot]
    pred_sub = np.asarray(pred)[idx_plot]

    ax_qq = axes[0, col]
    r_sorted = np.sort(r_sub)
    probs = (np.arange(1, len(r_sorted) + 1) - 0.5) / len(r_sorted)
    q_teorico = norm.ppf(probs)

    ax_qq.scatter(q_teorico, r_sorted, s=4, alpha=0.35, color="#1f77b4", rasterized=True)
    ax_qq.plot([-4, 4], [-4, 4], color="#d62728", linestyle="--", linewidth=1.5, label="Normal(0,1)")
    ax_qq.set_title(f"Q-Q Plot — {nome}", fontsize=11, fontweight="bold")
    ax_qq.set_xlabel("Quantis Teóricos N(0, 1)")
    ax_qq.set_ylabel("Resíduos Quantílicos" if col == 0 else "")
    ax_qq.set_xlim(-4.5, 4.5)
    ax_qq.set_ylim(-8.5, 8.5)
    ax_qq.grid(alpha=0.25)
    ax_qq.legend(loc="upper left", frameon=True)

    ax_rv = axes[1, col]
    ax_rv.scatter(np.log1p(pred_sub), r_sub, s=3, alpha=0.2, color="#2ca02c", rasterized=True)
    ax_rv.axhline(0, color="black", linestyle="-", linewidth=1.0)
    ax_rv.axhline(1.96, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_rv.axhline(-1.96, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_rv.set_title(f"Resíduos vs. Ajustados — {nome}", fontsize=11, fontweight="bold")
    ax_rv.set_xlabel("log(1 + Demanda Predita)")
    ax_rv.set_ylabel("Resíduos Quantílicos" if col == 0 else "")
    ax_rv.set_ylim(-8.5, 8.5)
    ax_rv.grid(alpha=0.25)

plt.tight_layout()
plt.show()