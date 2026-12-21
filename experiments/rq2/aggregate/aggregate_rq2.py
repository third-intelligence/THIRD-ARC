"""Recompute the RQ2 common-rule results (Section 4.3, Appendix I.2) without API calls.

Inputs:
  ../selection/selected_conditions.csv               40 selected conditions
  work/rq2/aggregate/inputs/run_outcomes.csv         1,000 runs, attainment within 15 actions (extract_run_outcomes.py)
  work/rq2/judgments/target_event_judgments.csv      2,000 target-event judgments (Sol, GLM; flatten_judgments.py)
  work/rq2/judgments/claim_judgments.csv             claim-side judgments of the same reports

Outputs (work/rq2/aggregate/out/, or --out):
  conditions.csv                 one row per model x game (counts out of 10 per arm)
  table2.csv                     Table 2
  table53a_target_reports.csv    Table 54 A
  table53b_attainment.csv        Table 54 B
  table54_directions.csv         Table 55
  table55_selected_mechanics.csv Table 56
  table56_qwen38max.csv          Table 57
  table57_opus5.csv              Table 58
  table58_claims.csv             Table 59
  table59_attaining_runs.csv     Table 60
  figure3_points.csv             Figure 3 data (one point per model x game x panel)
  attainment_inference.json      CMH test, odds ratio, sign-flip and leave-one-out analyses
  summary_numbers.json           other numbers quoted in Section 4.3 and Appendix I.2

  qwen38max_pairwise_inference.json nine pairwise comparisons, counts and inference
  qwen38max_three_conditions.csv   None / Target-only / Target+Change per outcome cell
  qwen38max_points_target_only.csv, qwen38max_points_target_change.csv  Qwen comparison points

  attainment_baseline_error_points.csv
  attainment_by_selection_error.csv
  nontarget_changes_after_message.csv

Percentages are printed with Python's format() (round half to even).
"""
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE.parents[2]
OUT = REPO / 'work/rq2/aggregate/out'
JUDGMENTS = REPO / 'work/rq2/judgments'
SELECTION = ROOT / 'selection'
OUTCOMES = REPO / 'work/rq2/aggregate/inputs/run_outcomes.csv'
MODELS = [('qwen38max', 'Qwen3.8-Max'), ('opus5', 'Opus5')]
JUDGES = ['Sol', 'GLM']
ARMS = ['none', 'target_only', 'target_change']


def read(p):
    return list(csv.DictReader(open(p)))


def write_table(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def pct(a, b, digits=1):
    return format(100 * a / b, f'.{digits}f')


def direction(a, b):
    return 'higher' if b > a else 'lower' if b < a else 'unchanged'


# ------------------------------------------------------------------ statistics (stdlib only)
def chi2_1df_sf(x):
    return math.erfc(math.sqrt(x / 2)) if x > 0 else 1.0


def cmh(strata):
    """strata: list of (a, b, c, d) = (second success, second failure, first success, first failure)."""
    num = den = sa = sea = var = 0.0
    sr = ss = spr = spsqr = sqs = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2:
            continue
        r, s = a * d / n, b * c / n
        p, q = (a + d) / n, (b + c) / n
        num += r
        den += s
        sa += a
        sea += (a + b) * (a + c) / n
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        sr, ss = sr + r, ss + s
        spr += p * r
        spsqr += p * s + q * r
        sqs += q * s
    out = {}
    if var > 0:
        x = (sa - sea) ** 2 / var
        xc = max(abs(sa - sea) - 0.5, 0) ** 2 / var
        out.update(chi2=x, p=chi2_1df_sf(x), chi2_corrected=xc, p_corrected=chi2_1df_sf(xc))
    if num > 0 and den > 0:
        orr = num / den
        v = spr / (2 * sr * sr) + spsqr / (2 * sr * ss) + sqs / (2 * ss * ss)
        se = math.sqrt(v)
        out.update(odds_ratio=orr, ci95_low=math.exp(math.log(orr) - 1.959964 * se),
                   ci95_high=math.exp(math.log(orr) + 1.959964 * se))
    return out


def sign_flip(diffs):
    nz = [d for d in diffs if d != 0]
    obs = sum(nz)
    total = two = one = 0
    for signs in itertools.product([1, -1], repeat=len(nz)):
        s = sum(x * y for x, y in zip(nz, signs))
        total += 1
        two += abs(s) >= abs(obs) - 1e-12
        one += s >= obs - 1e-12
    return dict(observed_sum=obs, games_nonzero=len(nz), p_two_sided=two / total, p_one_sided=one / total)


# ------------------------------------------------------------------ mixed-model attainment inference
def random_intercept_logistic(strata, quadrature_points=640):
    """Marginal logistic likelihood with a normal game intercept; second vs first arm."""
    import numpy as np
    from scipy.optimize import brentq, minimize, root
    from scipy.special import expit, logsumexp, ndtri, roots_hermitenorm

    y1, n1, y0, n0 = np.array([(a, a + b, c, c + d) for a, b, c, d in strata], dtype=float).T
    nodes, weights = roots_hermitenorm(quadrature_points)
    # Discard weights that underflow to zero at the outermost nodes.
    nodes, weights = nodes[weights > 0], weights[weights > 0]
    log_weights = np.log(weights) - 0.5 * math.log(2 * math.pi)

    def fit(null):
        def evaluate(parameters):
            alpha = parameters[0]
            beta = 0.0 if null else parameters[1]
            log_sigma = parameters[-1]
            variance = np.exp(2 * log_sigma)
            modes, scales = [], []
            for a, n, c, m in zip(y1, n1, y0, n0):
                def score(b):
                    return a + c - n * expit(alpha + beta + b) - m * expit(alpha + b) - b / variance
                b = brentq(score, variance * (a + c - n - m) - 1,
                           variance * (a + c) + 1, xtol=1e-12)
                p0, p1 = expit(alpha + b), expit(alpha + beta + b)
                modes.append(b)
                scales.append(1 / math.sqrt(m * p0 * (1 - p0) + n * p1 * (1 - p1) + 1 / variance))
            scales = np.array(scales)
            b = np.array(modes)[:, None] + scales[:, None] * nodes
            eta0, eta1 = alpha + b, alpha + beta + b
            p0, p1 = expit(eta0), expit(eta1)
            log_terms = (y0[:, None] * eta0 - n0[:, None] * np.logaddexp(0, eta0)
                         + y1[:, None] * eta1 - n1[:, None] * np.logaddexp(0, eta1)
                         - b * b / (2 * variance) - log_sigma
                         + log_weights + nodes * nodes / 2 + np.log(scales)[:, None])
            log_marginal = logsumexp(log_terms, axis=1)
            posterior = np.exp(log_terms - log_marginal[:, None])
            scores = np.stack((y0[:, None] + y1[:, None] - n0[:, None] * p0 - n1[:, None] * p1,
                               y1[:, None] - n1[:, None] * p1, b * b / variance - 1), axis=2)
            hessians = np.zeros((*b.shape, 3, 3))
            v0, v1 = n0[:, None] * p0 * (1 - p0), n1[:, None] * p1 * (1 - p1)
            hessians[:, :, 0, 0] = -v0 - v1
            hessians[:, :, 0, 1] = hessians[:, :, 1, 0] = -v1
            hessians[:, :, 1, 1] = -v1
            hessians[:, :, 2, 2] = -2 * b * b / variance
            if null:
                scores = scores[:, :, [0, 2]]
                hessians = hessians[:, :, [0, 2]][:, :, :, [0, 2]]
            # Posterior score identities give the marginal observed information.
            gradient = np.sum(posterior[:, :, None] * scores, axis=1)
            hessian = (np.sum(posterior[:, :, None, None]
                              * (hessians + scores[:, :, :, None] * scores[:, :, None, :]), axis=1)
                       - gradient[:, :, None] * gradient[:, None, :])
            return log_marginal.sum(), gradient.sum(axis=0), hessian.sum(axis=0)

        def objective(parameters):
            loglik, gradient, _ = evaluate(parameters)
            return -loglik, -gradient

        initial = [-3.0, 1.0] if null else [-3.0, 1.0, 1.0]
        optimum = minimize(objective, initial, jac=True, method='BFGS',
                           options=dict(gtol=1e-9, maxiter=300))
        # Refine the score root when likelihood differences reach machine precision.
        solution = root(lambda p: evaluate(p)[1], optimum.x,
                        jac=lambda p: evaluate(p)[2], tol=1e-10)
        loglik, gradient, hessian = evaluate(solution.x)
        if (not np.isfinite(loglik) or not np.all(np.isfinite(gradient))
                or np.max(np.abs(gradient)) > 1e-7
                or not np.all(np.linalg.eigvalsh(-hessian) > 0)
                or loglik < -optimum.fun - 1e-8):
            raise RuntimeError('Random-intercept logistic fit did not converge')
        return solution.x, loglik, -hessian

    parameters, loglik, information = fit(False)
    _, null_loglik, _ = fit(True)
    beta = float(parameters[1])
    se = math.sqrt(float(np.linalg.inv(information)[1, 1]))
    critical = float(ndtri(0.975))
    return dict(odds_ratio=math.exp(beta), ci95_low=math.exp(beta - critical * se),
                ci95_high=math.exp(beta + critical * se),
                wald_p=chi2_1df_sf((beta / se) ** 2),
                likelihood_ratio_p=chi2_1df_sf(max(0.0, 2 * float(loglik - null_loglik))),
                random_intercept_variance=math.exp(2 * float(parameters[-1])))


# ------------------------------------------------------------------ main
def comparison_tables(message_arm, models, sensitivity_models=()):
    arms = ['none', message_arm]
    def output(name):
        return OUT / name
    def write(name, rows):
        write_table(name, rows)
    conds = read(SELECTION / 'selected_conditions.csv')
    outcomes = read(OUTCOMES)
    targets = read(JUDGMENTS / 'target_event_judgments.csv')
    claims = read(JUDGMENTS / 'claim_judgments.csv')

    conds = [c for c in conds if c['model'] in {m for m, _ in models}]
    outcomes = [r for r in outcomes if r['model'] in {m for m, _ in models} and r['arm'] in arms]
    targets = [r for r in targets if r['model'] in {m for m, _ in models} and r['arm'] in arms]
    claims = [r for r in claims if r['model'] in {m for m, _ in models} and r['arm'] in arms]
    attain = {(r['model'], r['game'], r['arm'], int(r['replicate'])): int(r['attained']) for r in outcomes}
    correct = {(r['model'], r['game'], r['arm'], int(r['replicate']), r['judge']): int(r['fully_correct']) for r in targets}
    assert len(attain) == 400 * len(models) and len(correct) == 800 * len(models)

    # per-condition counts
    rows = []
    C = {}
    for c in conds:
        m, g = c['model'], c['game']
        x = dict(model=m, game=g, mechanic=c['mechanic'], source_run=c['source_run'], step=c['step'], gt_event_id=c['gt_event_id'])
        for arm in arms:
            reps = sorted(k[3] for k in attain if k[:3] == (m, g, arm))
            assert reps == list(range(1, 11)), (m, g, arm)
            x[f'n_{arm}'] = len(reps)
            x[f'attained_{arm}'] = sum(attain[(m, g, arm, r)] for r in reps)
            for j in JUDGES:
                x[f'{j}_correct_{arm}'] = sum(correct[(m, g, arm, r, j)] for r in reps)
        rows.append(x)
        C[(m, g)] = x
    write('conditions.csv', rows)
    games = sorted({c['game'] for c in conds})

    # Tables 56-58
    write('table55_selected_mechanics.csv', [dict(game=g.upper(), **{name: C[(m, g)]['mechanic'] for m, name in models}) for g in games])
    for m, name in models:
        t = []
        for g in games:
            x = C[(m, g)]
            t.append(dict(game=g.upper(), source_run=x['source_run'], step=x['step'], gt=x['gt_event_id'],
                          attainment=f"{x['attained_none']}/10 → {x[f'attained_{message_arm}']}/10",
                          target_report_sol=f"{x['Sol_correct_none']}/10 → {x[f'Sol_correct_{message_arm}']}/10",
                          target_report_glm=f"{x['GLM_correct_none']}/10 → {x[f'GLM_correct_{message_arm}']}/10"))
        write('table56_qwen38max.csv' if m == 'qwen38max' else 'table57_opus5.csv', t)

    # Table 54 / 55
    t53a, t53b, t54 = [], [], []
    for m, name in models:
        xs = [C[(m, g)] for g in games]
        for j in JUDGES:
            a, b = sum(x[f'{j}_correct_none'] for x in xs), sum(x[f'{j}_correct_{message_arm}'] for x in xs)
            t53a.append(dict(model=name, judge=j, games=f'{len(xs)}/20', none=f'{a}/200 ({pct(a, 200)}%)',
                             **{message_arm: f'{b}/200 ({pct(b, 200)}%)'}, difference_pp=f'{100 * (b - a) / 200:+.1f}'))
        a, b = sum(x['attained_none'] for x in xs), sum(x[f'attained_{message_arm}'] for x in xs)
        t53b.append(dict(model=name, games=f'{len(xs)}/20', none=f'{a}/200 ({pct(a, 200)}%)',
                         **{message_arm: f'{b}/200 ({pct(b, 200)}%)'}, difference_pp=f'{100 * (b - a) / 200:+.1f}'))
    order = [(m, name, measure, key) for m, name in models
             for measure, key in [('Target report (Sol)', 'Sol_correct'), ('Target report (GLM)', 'GLM_correct')]]
    order += [(m, name, 'Attainment', 'attained') for m, name in models]
    for m, name, measure, key in order:
        ds = [direction(C[(m, g)][f'{key}_none'], C[(m, g)][f'{key}_{message_arm}']) for g in games]
        t54.append(dict(model=name, measure=measure, completed=len(ds), improved=ds.count('higher'),
                        unchanged=ds.count('unchanged'), decreased=ds.count('lower')))
    write('table53a_target_reports.csv', t53a)
    write('table53b_attainment.csv', t53b)
    write('table54_directions.csv', t54)

    # Table 59 (claims)
    by_report = defaultdict(list)
    for cl in claims:
        by_report[(cl['model'], cl['game'], cl['arm'], int(cl['replicate']), cl['judge'])].append(cl)
    claim_stats = {}
    t58 = []
    for m, name in models:
        for j in JUDGES:
            row = dict(model=name, judge=j)
            for arm in arms:
                keys = [(m, g, arm, r, j) for g in games for r in range(1, 11)]
                any_u = sum(any(c['classification'] == 'unsupported' for c in by_report[k]) for k in keys)
                tgt_u = sum(any(c['classification'] == 'unsupported' and c['about_target'] == '1' for c in by_report[k]) for k in keys)
                cnt = defaultdict(int)
                for k in keys:
                    for c in by_report[k]:
                        cnt[c['classification']] += 1
                share = cnt['linked'] / (cnt['linked'] + cnt['unsupported'] + cnt['indeterminate'])
                claim_stats[(m, j, arm)] = dict(any=any_u, target=tgt_u, linked_share=share, counts=dict(cnt))
                row[f'{arm}_any'] = f'{any_u}/200'
                row[f'{arm}_target'] = f'{tgt_u}/200'
                row[f'{arm}_linked_share'] = format(100 * share, '.0f') + '%'
            t58.append(row)
    write('table58_claims.csv', t58)

    # Table 60 and Table 2
    t59, t2 = [], []
    att_stats = {}
    for m, name in models:
        for j in JUDGES:
            row = dict(model=name, judge=j)
            tot_att = tot_att_ok = tot_ok = 0
            for arm in arms:
                keys = [(m, g, arm, r) for g in games for r in range(1, 11)]
                att = [k for k in keys if attain[k]]
                ok = sum(correct[k + (j,)] for k in att)
                allok = sum(correct[k + (j,)] for k in keys)
                row[f'{arm}_attaining'] = f'{ok}/{len(att)}'
                row[f'{arm}_all_runs'] = format(100 * allok / len(keys), '.0f') + '%'
                tot_att += len(att)
                tot_att_ok += ok
                tot_ok += allok
                att_stats[(m, j, arm)] = (ok, len(att), allok, len(keys))
            row['both_attaining'] = f'{tot_att_ok}/{tot_att}'
            row['both_all_runs'] = format(100 * tot_ok / 400, '.0f') + '%'
            t59.append(row)
            a53 = [r for r in t53a if r['model'] == name and r['judge'] == j][0]
            b53 = [r for r in t53b if r['model'] == name][0]
            cs_b, cs_i = claim_stats[(m, j, 'none')], claim_stats[(m, j, message_arm)]
            t2.append(dict(model=name, judge=j,
                           target_report_pct=f"{a53['none'].split('(')[1][:-2]} → {a53[message_arm].split('(')[1][:-2]}",
                           attainment_pct=f"{b53['none'].split('(')[1][:-2]} → {b53[message_arm].split('(')[1][:-2]}",
                           unsupported_target_claims=f"{cs_b['target']} → {cs_i['target']}",
                           linked_share_pct=f"{100 * cs_b['linked_share']:.0f} → {100 * cs_i['linked_share']:.0f}",
                           correct_among_attaining_pct=format(100 * tot_att_ok / tot_att, '.0f'),
                           correct_among_all_runs_pct=format(100 * tot_ok / 400, '.0f')))
    write('table59_attaining_runs.csv', t59)
    write('table2.csv', t2)

    # Figure 3 points
    fig = []
    for m, name in models:
        for g in games:
            x = C[(m, g)]
            for panel, key in [('attainment', 'attained'), ('target_report_sol', 'Sol_correct'), ('target_report_glm', 'GLM_correct')]:
                a, b = x[f'{key}_none'], x[f'{key}_{message_arm}']
                fig.append(dict(model=name, panel=panel, game=g.upper(), none_pct=10 * a, **{f'{message_arm}_pct': 10 * b},
                                direction=direction(a, b)))
    write('figure3_points.csv', fig)

    # Attainment inference (Qwen3.8-Max primary; Opus5 reported for completeness)
    inference = {}
    for m, name in models:
        strata = {g: (C[(m, g)][f'attained_{message_arm}'], 10 - C[(m, g)][f'attained_{message_arm}'],
                      C[(m, g)]['attained_none'], 10 - C[(m, g)]['attained_none']) for g in games}
        res = cmh(list(strata.values()))
        if m in sensitivity_models:
            diffs = {g: C[(m, g)][f'attained_{message_arm}'] - C[(m, g)]['attained_none'] for g in games}
            res['sign_flip'] = sign_flip(list(diffs.values()))
            informative = [g for g in games if strata[g][0] + strata[g][2] > 0]
            loo = {g.upper(): cmh([v for h, v in strata.items() if h != g]).get('p') for g in informative}
            res['leave_one_out_p'] = loo
            if loo:
                res['leave_one_out_p_min'] = min(loo.values())
                res['leave_one_out_p_max'] = max(loo.values())
                res['leave_one_out_p_max_game'] = max(loo, key=loo.get)
            largest = max(games, key=lambda g: diffs[g])
            res['largest_increase_game'] = largest.upper()
            res['p_excluding_largest_increase'] = loo.get(largest.upper())
            res['games_no_attainment_either_arm'] = sum(1 for g in games if strata[g][0] + strata[g][2] == 0)
        res['random_intercept_logistic'] = random_intercept_logistic(list(strata.values()))
        inference[name] = res
    inference['combined_models'] = dict(sign_flip=sign_flip([
        sum(C[(m, g)][f'attained_{message_arm}'] - C[(m, g)]['attained_none'] for m, _ in models)
        for g in games]))
    output('attainment_inference.json').write_text(json.dumps(inference, indent=1) + '\n')

    # Other numbers in Section 4.3 / Appendix I.2
    summary = {}
    for m, name in models:
        s = {}
        for j in JUDGES:
            both = sum(1 for g in games if C[(m, g)][f'attained_{message_arm}'] > C[(m, g)]['attained_none']
                       and C[(m, g)][f'{j}_correct_{message_arm}'] > C[(m, g)][f'{j}_correct_none'])
            s[f'games_improved_in_both_attainment_and_report_{j}'] = both
            imp = [g for g in games if C[(m, g)][f'{j}_correct_{message_arm}'] > C[(m, g)][f'{j}_correct_none']]
            s[f'report_improved_games_{j}'] = len(imp)
            s[f'attainment_in_report_improved_games_{j}'] = (
                f"{sum(C[(m, g)]['attained_none'] for g in imp)}/{10 * len(imp)} → "
                f"{sum(C[(m, g)][f'attained_{message_arm}'] for g in imp)}/{10 * len(imp)}")
            s[f'checkpoints_none_report_at_least_9of10_{j}'] = sum(1 for g in games if C[(m, g)][f'{j}_correct_none'] >= 9)
            ok, n_att, _, _ = att_stats[(m, j, 'none')]
            s[f'attaining_none_runs_with_inaccurate_first_report_{j}'] = n_att - ok
        s['attaining_runs_both_conditions'] = sum(att_stats[(m, 'Sol', arm)][1] for arm in arms)
        s['attainment_increases'] = {g.upper(): f"{C[(m, g)]['attained_none']}/10 → {C[(m, g)][f'attained_{message_arm}']}/10"
                                     for g in games if C[(m, g)][f'attained_{message_arm}'] > C[(m, g)]['attained_none']}
        s['attainment_decreases'] = {g.upper(): f"{C[(m, g)]['attained_none']}/10 → {C[(m, g)][f'attained_{message_arm}']}/10"
                                     for g in games if C[(m, g)][f'attained_{message_arm}'] < C[(m, g)]['attained_none']}
        s['claim_counts'] = {f'{j}_{arm}': claim_stats[(m, j, arm)]['counts'] for j in JUDGES for arm in arms}
        summary[name] = s
    output('summary_numbers.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('wrote', len(list(OUT.iterdir())), 'files to', OUT)



def pairwise_inference(first, second, games):
    """CMH/RBG, exact two-sided sign-flip (including ties), and all-game deletion."""
    strata = {g: (second[g], 10 - second[g], first[g], 10 - first[g]) for g in games}
    res = cmh(list(strata.values()))
    res['sign_flip'] = sign_flip([second[g] - first[g] for g in games])
    loo = {g.upper(): cmh([v for h, v in strata.items() if h != g]).get('p') for g in games}
    res['leave_one_out_p'] = loo
    res['leave_one_out_p_min'] = min(loo.values())
    res['leave_one_out_p_max'] = max(loo.values())
    res['leave_one_out_p_max_game'] = max(loo, key=loo.get)
    return res


def three_condition_tables():
    """Qwen3.8-Max: nine pairwise tests, three-condition table and comparison points."""
    outcomes = [r for r in read(OUTCOMES) if r['model'] == 'qwen38max']
    targets = [r for r in read(JUDGMENTS / 'target_event_judgments.csv') if r['model'] == 'qwen38max']
    selected = {r['game']: r for r in read(SELECTION / 'selected_conditions.csv') if r['model'] == 'qwen38max'}
    games = sorted(selected)
    counts = {}
    for arm in ARMS:
        for measure in ['attained', 'Sol_correct', 'GLM_correct']:
            counts[(arm, measure)] = {}
            for g in games:
                if measure == 'attained':
                    rs = [r for r in outcomes if r['game'] == g and r['arm'] == arm]
                    values = [int(r['attained']) for r in rs]
                else:
                    rs = [r for r in targets if r['game'] == g and r['arm'] == arm and r['judge'] == measure.split('_')[0]]
                    values = [int(r['fully_correct']) for r in rs]
                assert len(rs) == 10 and sorted(int(r['replicate']) for r in rs) == list(range(1, 11))
                counts[(arm, measure)][g] = sum(values)
    tests = {}
    for a, b in [('none', 'target_only'), ('target_only', 'target_change'), ('none', 'target_change')]:
        tests[a + ' → ' + b] = {}
        for label, measure in [('Attainment', 'attained'), ('Report (Sol)', 'Sol_correct'), ('Report (GLM)', 'GLM_correct')]:
            first, second = counts[(a, measure)], counts[(b, measure)]
            tests[a + ' → ' + b][label] = dict({a: f'{sum(first.values())}/200', b: f'{sum(second.values())}/200'},
                                                  **pairwise_inference(first, second, games))
    (OUT / 'qwen38max_pairwise_inference.json').write_text(json.dumps(tests, indent=1) + '\n')
    rows = []
    measures = [('attainment', 'attained'), ('target_report_sol', 'Sol_correct'), ('target_report_glm', 'GLM_correct')]
    for g in games:
        c = selected[g]
        row = dict(game=g.upper(), source_run=c['source_run'], step=c['step'], gt=c['gt_event_id'])
        for label, measure in measures:
            row[label] = ' / '.join(f'{counts[(a, measure)][g]}/10' for a in ARMS)
        rows.append(row)
    total = dict(game='Total', source_run='', step='', gt='')
    for label, measure in measures:
        total[label] = ' / '.join(f'{sum(counts[(a, measure)].values())}/200' for a in ARMS)
    write_table('qwen38max_three_conditions.csv', rows + [total])
    # Qwen3.8-Max comparison points: None/Target-only and None/Target+Change.
    points = []
    for g in games:
        for panel, measure in measures:
            a, b = counts[('none', measure)][g], counts[('target_only', measure)][g]
            points.append(dict(model='Qwen3.8-Max', panel=panel, game=g.upper(),
                               none_pct=10 * a, target_only_pct=10 * b, direction=direction(a, b)))
    write_table('qwen38max_points_target_only.csv', points)
    write_table('qwen38max_points_target_change.csv', [r for r in read(OUT / 'figure3_points.csv') if r['model'] == 'Qwen3.8-Max'])


def report_group_tables():
    """Pool first-report correctness and attainment over selected point groups."""
    arms = ['none', 'target_change']
    conds = read(SELECTION / 'selected_conditions.csv')
    points = {(c['model'], c['game']): c for c in conds}
    assert len(points) == len(conds) == 40
    expected = {(m, g, arm, rep) for m, g in points
                for arm in arms for rep in range(1, 11)}

    def run_key(r):
        return r['model'], r['game'], r['arm'], int(r['replicate'])

    outcomes = [r for r in read(OUTCOMES) if r['arm'] in arms]
    targets = [r for r in read(JUDGMENTS / 'target_event_judgments.csv') if r['arm'] in arms]
    attain = {run_key(r): int(r['attained']) for r in outcomes}
    correct = {run_key(r) + (r['judge'],): int(r['fully_correct']) for r in targets}
    assert len(outcomes) == len(attain) == len(expected) and set(attain) == expected
    assert len(targets) == len(correct) == 2 * len(expected)
    assert set(correct) == {k + (j,) for k in expected for j in JUDGES}
    assert set(attain.values()) <= {0, 1} and set(correct.values()) <= {0, 1}

    def pool(selected, judge):
        row = dict(n_points=len(selected))
        for arm in arms:
            keys = [(m, g, arm, rep) for m, g in selected for rep in range(1, 11)]
            row[f'n_{arm}'] = len(keys)
            row[f'correct_{arm}'] = sum(correct[k + (judge,)] for k in keys)
            row[f'attained_{arm}'] = sum(attain[k] for k in keys)
        return row

    rows = []
    for m, name in MODELS:
        selected = sorted(k for k in points if k[0] == m)
        for judge in JUDGES:
            kept = [(m, g) for m, g in selected
                    if sum(correct[(m, g, 'none', rep, judge)] for rep in range(1, 11)) < 9]
            total = pool(selected, judge)
            rows.append(dict(model=name, judge=judge, n_selected=len(selected),
                             n_excluded=len(selected) - len(kept),
                             baseline_correct_min=9, n_replicates=10,
                             all_correct_none=total['correct_none'], all_n_none=total['n_none'],
                             **pool(kept, judge)))
    write_table('attainment_baseline_error_points.csv', rows)

    source = read(REPO / 'results/rq2/selection/inputs/rq1_sol_event_judgments_qwen38max_opus5.csv')
    selected_events = defaultdict(list)
    for e in source:
        k = (e['model'], e['game'])
        if k not in points:
            continue
        c = points[k]
        if (e['seed'], e['step'], e['gt_event_id']) == (c['source_run'], c['step'], c['gt_event_id']):
            selected_events[k].append(e)
    error = {}
    for k, c in points.items():
        matches = selected_events[k]
        assert len(matches) == 1, (k, 'selection event')
        e = matches[0]
        assert e['mechanic'] == c['mechanic'], k
        if e['reported'] == '0':
            error[k] = 'unreported'
        elif e['reported'] == '1' and e['entity'] in ('0', '1') and e['content'] in ('0', '1') and '0' in (e['entity'], e['content']):
            error[k] = 'misdescribed'
        else:
            raise ValueError(f'indeterminate selection error: {k}')
    rows = []
    for kind in ('unreported', 'misdescribed'):
        for m, name in MODELS + [(None, 'both models')]:
            selected = sorted(k for k in points if error[k] == kind and (m is None or k[0] == m))
            rows.append(dict(error_at_selection=kind, model=name, judge='Sol', **pool(selected, 'Sol')))
    write_table('attainment_by_selection_error.csv', rows)

    counts = defaultdict(lambda: [0, 0])
    seen = set()
    target_seen = set()
    for e in read(JUDGMENTS / 'event_judgments.csv'):
        if e['arm'] not in arms:
            continue
        k = run_key(e) + (e['judge'],)
        event_key = k + (int(e['gt_event_id']),)
        assert k in correct and event_key not in seen, event_key
        seen.add(event_key)
        assert e['reported'] in ('0', '1'), event_key
        assert e['reported'] == '0' or (e['entity'] in ('0', '1') and e['content'] in ('0', '1')), event_key
        fc = int(e['fully_correct'])
        assert fc == int(e['reported'] == e['entity'] == e['content'] == '1'), event_key
        if e['gt_event_id'] == points[k[:2]]['gt_event_id']:
            assert fc == correct[k], event_key
            target_seen.add(k)
            continue
        cell = counts[(e['model'], e['game'], e['judge'], e['arm'])]
        cell[0] += fc
        cell[1] += 1
    assert target_seen == set(correct)
    rows = []
    for m, name in MODELS:
        selected = sorted(g for mm, g in points if mm == m)
        for judge in JUDGES:
            games = [g for g in selected if any(counts[(m, g, judge, arm)][1] for arm in arms)]
            directions = []
            for g in games:
                a, n = counts[(m, g, judge, 'none')]
                b, d = counts[(m, g, judge, 'target_change')]
                assert n > 0 and d > 0, (m, g, judge)
                directions.append(direction(a * d, b * n))
            row = dict(model=name, judge=judge, n_selected=len(selected), n_points=len(games))
            for arm in arms:
                row[f'n_{arm}'] = sum(counts[(m, g, judge, arm)][1] for g in games)
                row[f'correct_{arm}'] = sum(counts[(m, g, judge, arm)][0] for g in games)
            row.update(decreased=directions.count('lower'), improved=directions.count('higher'),
                       unchanged=directions.count('unchanged'))
            rows.append(row)
    write_table('nontarget_changes_after_message.csv', rows)


def main():
    conds = read(SELECTION / 'selected_conditions.csv')
    expected = {(c['model'], c['game'], a, r)
                for c in conds
                for a in (('none', 'target_only', 'target_change') if c['model'] == 'qwen38max' else ('none', 'target_change'))
                for r in range(1, 11)}
    outcomes = read(OUTCOMES)
    targets = read(JUDGMENTS / 'target_event_judgments.csv')
    got = [(r['model'], r['game'], r['arm'], int(r['replicate'])) for r in outcomes]
    judged = [(r['model'], r['game'], r['arm'], int(r['replicate']), r['judge']) for r in targets]
    assert len(got) == 1000 and set(got) == expected
    assert len(judged) == 2000 and set(judged) == {k + (j,) for k in expected for j in JUDGES}
    comparison_tables('target_change', MODELS, sensitivity_models=('qwen38max',))
    three_condition_tables()
    report_group_tables()


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=OUT, help='output directory (default: work/rq2/aggregate/out/)')
    ap.add_argument('--judgments-dir', type=Path, default=JUDGMENTS, help='directory with target_event_judgments.csv and claim_judgments.csv')
    ap.add_argument('--selection-dir', type=Path, default=SELECTION, help='directory with selected_conditions.csv')
    ap.add_argument('--outcomes', type=Path, default=OUTCOMES, help='run_outcomes.csv of extract_run_outcomes.py')
    _a = ap.parse_args()
    OUT, JUDGMENTS, SELECTION, OUTCOMES = _a.out, _a.judgments_dir, _a.selection_dir, _a.outcomes
    main()
