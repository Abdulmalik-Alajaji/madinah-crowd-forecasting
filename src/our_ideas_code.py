# ==================== SWITCHES (defaults; the last cell sets them per configuration) ====================
# ===================== EXPERIMENT SWITCHES (changes-to-make.md) =====================
# Default values only: the LOOP cell at the end sets these switches itself, one configuration after another.
EXP_SAME_WEEKDAY = True              # 1  usual curve: Friday from Fridays only, Saturday from Saturdays only
EXP_UPWEIGHT = True                  # 2  forecast: rows with a big change after now weigh more
UW_FACTOR, UW_PCT, UW_MIN_PEOPLE = 2.0, 0.25, 5.0
EXP_ALIGN_ADHAN = True               # 3  usual curves: the other days are lined up on the adhan before the median
EXP_CHANGE_BOTH = True               # 4  us_cv_change only from the days seen at BOTH now and now + H
EXP_JW_CAP = True                    # 5  minutes since jumuah stop at JW_CAP_MIN
JW_CAP_MIN = 180
EXP_PEAK_AFTER = True                # 6  each camera's crowd peak is searched from PK_START_MIN after the adhan
PK_START_MIN = 10
EXP_SAT_FILL = True                  # 7  Saturday from SAT_MORNING_END on gets SAT_FILL in the jumuah columns
SAT_FILL, SAT_MORNING_END = 1000.0, 11 * 60
EXP_JM_BLANK = True                  # 9  forecast, Friday, JM_BEFORE_MIN before the jumuah adhan: prayer columns empty
JM_BEFORE_MIN = 90
EXP_MID = True                       # 10 missing: us_rf_mid = mean of the straight line and the closest camera
EXP_MID_DROP_LINE = False            # 10 case 3: also leave us_rf_line out of the model
EXP_VOL_CHECK = False                # 12 missing: closest-camera estimate replaced by the straight line when that
VOL_FACTOR = 2.0                     #    camera moves inside the gap more than VOL_FACTOR x its usual minute-to-minute move
EXP_CL3 = False                      # 13 missing: us_rf_closest = median of the CL_K closest cameras, each smoothed
CL_K, CL_SMOOTH = 3, 3

# the teammate's best configuration per type, from his ablation table in the earlier backtest run (the ablation
# itself is skipped here to save time; all of our us_ columns are added on top, like "plus")
EXP_FIXED_BEST = {"forecast": "+ iqamah+exit from data pd_", "hidden": "ALL minus analog prayer profile an_",
                  "hidden-future": "+ iqamah+exit convention ph_", "missing": "ALL minus camera role ro_"}

import glob as exp_glob
for exp_f in exp_glob.glob(os.path.join(OUT, "submission*.csv")):  # old files of an earlier run
    os.remove(exp_f)


def us_align(t_, r_, rec):
    """the table of recording r_ re-read on the clock of recording rec: each minute is moved by the adhan difference
    of the nearest prayers, changing smoothly (linearly) between two prayers"""
    if r_[:8] == rec[:8]:
        return t_
    a_rec = PRAYER_TIMES.loc[rec[:8], PRAYERS].to_numpy(float)
    a_r = PRAYER_TIMES.loc[r_[:8], PRAYERS].to_numpy(float)
    grid = np.arange(int(t_.index.min()) - 30, int(t_.index.max()) + 31)
    src = np.rint(grid + np.interp(grid, a_rec, a_r - a_rec)).astype(int)
    out = pd.DataFrame(t_.reindex(src).to_numpy(float), index=grid, columns=t_.columns)
    return out.dropna(how="all")


_exp_aprof = {}


def exp_aligned_profile(rec, recs):
    """like id_profile(recs), but every recording is first lined up on the adhan of rec (item 3)"""
    key = (rec, tuple(sorted(recs)))
    if key not in _exp_aprof:
        prof = {}
        tabs = {r: us_align(ID_TABLES[r], r, rec) for r in key[1]}
        for c in ID_ALL:
            parts = [tabs[r][c].rename(r) for r in key[1] if c in tabs[r].columns]
            if parts:
                per_min = pd.concat(parts, axis=1).sort_index()
                prof[c] = np.log1p(per_min.median(axis=1).rolling(15, center=True, min_periods=3).median())
        _exp_aprof[key] = prof
    return _exp_aprof[key]


if "_id_curve_orig" not in globals():
    _id_curve_orig = id_curve


def exp_id_curve_aligned(rec, cam, minutes, mode="all"):
    """id_curve with the other days lined up on the adhan (item 3, for us_cv_sameday and us_cv_friwin)"""
    m = np.atleast_1d(np.asarray(minutes)).astype(int)
    if mode == "same day":
        return id_prof_at(exp_aligned_profile(rec, id_others(rec, True)), cam, m)
    out = id_prof_at(exp_aligned_profile(rec, id_others(rec)), cam, m)
    if mode == "friday windows":
        inside = id_window_of(rec, m)[0] >= 0
        if inside.any():
            out = np.where(inside, id_prof_at(exp_aligned_profile(rec, id_others(rec, True)), cam, m), out)
    return out


id_curve = exp_id_curve_aligned if EXP_ALIGN_ADHAN else _id_curve_orig

print({k: v for k, v in globals().items() if k.startswith("EXP_") and isinstance(v, bool)})


# ==================== OUR us_ COLUMNS (add1x): items 1, 3, 4, 5, 6, 7, 9, 12 are marked 'item N' ====================
# ===================== ADDED 1/4: our ideas as NEW columns only (prefix us_), with the EXPERIMENT switches =====================
# Nothing in the teammate's cells is changed. The four wrappers below call his functions exactly as they are and
# only ADD columns next to his:
#   us_cv_  the usual count of this camera at this minute of the day (median of the OTHER recordings, 15-minute
#           smoothed, log) and its distance from the last value / the reference
#   us_rf_  the reference estimate: hidden / hidden-future = the best visible camera x its ratio, missing = the
#           straight line across the gap, forecast = the estimate from the closest camera; hidden also gets the
#           estimate from every camera (ratio x that camera)
#   us_pt_  minutes from dhuhr on Friday (jumuah_dist); forecast also gets the per-camera crowd-peak prayer times
#   us_id_  the camera number (forecast only: the teammate's forecast model has no camera column)
#   and the winners of bench 3 (helpers in the cell above):
#   forecast: us_pca_1..3 (summary of cameras A-H at now)
#   hidden: us_cv_friwin (usual curve with the Friday windows), us_tm_minute (minute of the day), us_rf_h1_dev /
#           us_rf_h1_est (today vs usual), us_rf_esth_* (ratio per hour of the day), us_pt_p_win / us_pt_in_win
#           (Friday clock)
#   hidden-future: us_cv_sameday (usual curve of the same weekday)
#   missing: us_cv_friwin, us_rf_closest (closest camera), us_rf_weighted (weighted estimate), us_pt_lift (Friday lift)
# Every us_ value of a recording comes from the OTHER recordings (never its own values). Forecast and
# hidden-future read only rows <= now of the same recording, like his columns.
# The cell "ADDED 2/4" puts these columns aside, so his parts 5, 6 and 7 run exactly as in his notebook.
us_t0 = time.time()


# ---------- the usual count of each camera at each minute (day curve) ----------
_us_curve = {}


def us_curve_days(exclude_rec):
    """the other recordings used for the usual curve of exclude_rec: same weekday only (item 1), lined up on the
    adhan of exclude_rec (item 3)"""
    dow = pd.Timestamp(exclude_rec[:8]).dayofweek
    out = {}
    for r_, t_ in ALL_TABLES.items():
        if r_ == exclude_rec or (EXP_SAME_WEEKDAY and pd.Timestamp(r_[:8]).dayofweek != dow):
            continue
        out[r_] = us_align(t_, r_, exclude_rec) if EXP_ALIGN_ADHAN else t_
    return out


_us_days_smooth = {}


def us_days_smooth(exclude_rec):
    """log1p of each other recording, 15-minute smoothed (item 4: change measured inside each day)"""
    if exclude_rec not in _us_days_smooth:
        _us_days_smooth[exclude_rec] = {r_: np.log1p(t_.rolling(15, center=True, min_periods=3).median())
                                        for r_, t_ in us_curve_days(exclude_rec).items()}
    return _us_days_smooth[exclude_rec]


def us_day_curve(exclude_rec):
    """log1p of the median count per camera and minute over the other recordings (15-minute smoothed)"""
    if exclude_rec not in _us_curve:
        prof = {}
        days = us_curve_days(exclude_rec)
        for c in ALL_CAMS:
            parts = [t_[c].rename(r_) for r_, t_ in days.items() if c in t_.columns]
            if parts:
                per_min = pd.concat(parts, axis=1).sort_index()
                prof[c] = np.log1p(per_min.median(axis=1).rolling(15, center=True, min_periods=3).median())
        _us_curve[exclude_rec] = pd.DataFrame(prof)
    return _us_curve[exclude_rec]


def us_curve_at(rec, cam, minutes):
    tab = us_day_curve(rec)
    m = np.atleast_1d(np.asarray(minutes)).astype(int)
    if cam not in tab.columns:
        return np.full(len(m), np.nan)
    return tab[cam].reindex(m).to_numpy(float)


# ---------- ratio of each hidden camera to every camera, and the reference (best camera x ratio) ----------
_us_ratio, _us_refstat = {}, {}


def us_pairs(exclude_rec, h, c):
    """the minutes where both h and c are seen, over the recordings other than exclude_rec"""
    ys, xs = [], []
    for r_, t_ in ALL_TABLES.items():
        if r_ == exclude_rec or h not in t_.columns or c not in t_.columns:
            continue
        a, b = t_[h].to_numpy(float), t_[c].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
        ys.append(a[ok]); xs.append(b[ok])
    if not ys:
        return np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(xs)


def us_refstat(exclude_rec, h):
    """per camera c: (k = median of h / c, mean |h - k x c|) over the other recordings, and h's median (fallback)"""
    key = (exclude_rec, h)
    if key not in _us_refstat:
        stats = {}
        for c in TRAIN_CAMS:
            if c == h:
                continue
            y_, x_ = us_pairs(exclude_rec, h, c)
            if len(y_) >= 30:
                k = float(np.median(y_ / x_))
                stats[c] = (k, float(np.mean(np.abs(y_ - k * x_))))
        vals = [t_[h].dropna().to_numpy(float) for r_, t_ in ALL_TABLES.items()
                if r_ != exclude_rec and h in t_.columns]
        fallback = float(np.median(np.concatenate(vals))) if vals and sum(map(len, vals)) else 0.0
        _us_refstat[key] = (stats, fallback)
    return _us_refstat[key]


def us_ratio(exclude_rec, h):
    stats = us_refstat(exclude_rec, h)[0]
    return np.array([stats[c][0] if c in stats else np.nan for c in TRAIN_CAMS])


def us_reference(rec, h, v):
    """reference of hidden camera h for the rows v (people of TRAIN_CAMS, hidden cameras already NaN): among the
    cameras seen in at least half of the rows, the one with the smallest error on the other recordings, x its ratio"""
    stats, fallback = us_refstat(rec, h)
    seen = np.isfinite(v).mean(axis=0)
    cands = [(stats[c][1], c) for k, c in enumerate(TRAIN_CAMS) if c in stats and seen[k] >= 0.5]
    if not cands:
        return np.full(len(v), fallback)
    best = min(cands)[1]
    x = v[:, TRAIN_CAMS.index(best)]
    return np.where(np.isfinite(x), stats[best][0] * x, fallback)


def us_line(tb, cam, minutes, start, end):
    """missing reference: straight line from the last value before the gap to the first value after it"""
    b_ = last_valid(grab(tb, range(start - 5, start), [cam]))[0]
    a_ = first_valid(grab(tb, range(end + 1, end + 6), [cam]))[0]
    b_ = a_ if not np.isfinite(b_) else b_
    a_ = b_ if not np.isfinite(a_) else a_
    frac = (np.asarray(minutes, dtype=float) - (start - 1)) / ((end + 1) - (start - 1))
    return b_ + (a_ - b_) * frac


# ---------- forecast: estimate from the closest camera (rows <= now only) ----------
def us_closest(t, now):
    """per camera of t: log estimate from its closest camera (smallest variance of the log ratio up to now) minus
    its own log value at its last seen minute"""
    v = t.loc[:now].reindex(columns=ALL_CAMS).to_numpy(float)
    est_one = np.full(len(ALL_CAMS), np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        log_v = np.log1p(v)
        log_gap = log_v[:, :, None] - log_v[:, None, :]
        n_pairs = np.isfinite(log_gap).sum(axis=0)
        var_ratio = np.nanvar(log_gap, axis=0)
        var_ratio[n_pairs < 5] = np.nan
        np.fill_diagonal(var_ratio, np.nan)
        for i in range(len(ALL_CAMS)):
            seen = np.flatnonzero(np.isfinite(v[:, i]))
            if len(seen) == 0:
                continue
            ref_pos = seen[-1]
            win = v[max(ref_pos - 4, 0):ref_pos + 1]
            for j in [j for j in np.argsort(var_ratio[i]) if np.isfinite(var_ratio[i, j])]:
                other_seen = np.flatnonzero(np.isfinite(v[:, j]))
                r_ref = win[:, i] / win[:, j]
                r_ref[~np.isfinite(r_ref)] = np.nan
                med = np.nanmedian(r_ref)
                if np.isfinite(med) and len(other_seen):
                    est_one[i] = np.log1p(med * v[other_seen[-1], j]) - np.log1p(v[ref_pos, i])
                    break
    return pd.Series(est_one, index=ALL_CAMS).reindex(t.columns)


# ---------- per-camera crowd-peak prayer times (learned from the train recordings) and jumuah_dist ----------
def us_peak_group(prayer, day):
    return f"dhuhr_{day}" if prayer == "dhuhr" else prayer


us_peak_rows = []
for us_rec, us_t in T_train.items():
    us_day = pd.Timestamp(us_rec[:8]).day_name()
    for us_cam in us_t.columns:
        us_s = us_t[us_cam].rolling(5, center=True, min_periods=3).median()
        for us_pr in PRAYERS:
            us_adh = int(PRAYER_TIMES.loc[us_rec[:8], us_pr])
            us_mins = range(us_adh + (PK_START_MIN if EXP_PEAK_AFTER else 0), us_adh + 61)
            if us_t[us_cam].reindex(us_mins).notna().mean() < 0.5:
                continue
            us_peak_rows.append({"camera": us_cam, "group": us_peak_group(us_pr, us_day),
                                 "after": int(us_s.reindex(us_mins).idxmax()) - us_adh})
US_OFFSET = (pd.DataFrame(us_peak_rows).groupby(["camera", "group"])["after"].median().to_dict()
             if us_peak_rows else {})
if EXP_PEAK_AFTER:
    print("crowd peak of each camera, minutes after the adhan (item 6):")
    display(pd.Series(US_OFFSET).unstack().round(0))
us_log = np.log1p(pd.concat([t_.reindex(columns=ALL_CAMS) for t_ in ALL_TABLES.values()]).to_numpy(float))
with np.errstate(all="ignore"), warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    us_gap = us_log[:, :, None] - us_log[:, None, :]
    us_n = np.isfinite(us_gap).sum(axis=0)
    us_var = np.nanvar(us_gap, axis=0)
us_var[us_n < 5] = np.nan
np.fill_diagonal(us_var, np.nan)
US_SIM = {c: [ALL_CAMS[k] for k in np.argsort(us_var[i]) if np.isfinite(us_var[i, k])] for i, c in enumerate(ALL_CAMS)}


def us_offset(cam, group):
    for other in [cam] + US_SIM[cam]:
        if (other, group) in US_OFFSET:
            return US_OFFSET[(other, group)]
    return 0.0


US_PEAK_TIMES = {}
for us_cam in ALL_CAMS:
    us_tbl = PRAYER_TIMES.astype(float).copy()
    for us_date in us_tbl.index:
        us_day = pd.Timestamp(us_date).day_name()
        for us_pr in PRAYERS:
            us_tbl.loc[us_date, us_pr] = PRAYER_TIMES.loc[us_date, us_pr] + us_offset(us_cam, us_peak_group(us_pr, us_day))
    US_PEAK_TIMES[us_cam] = us_tbl


def us_prayer_dist(rec, minutes, cam):
    """signed minutes from the nearest crowd-peak time of this camera"""
    times = US_PEAK_TIMES[cam].loc[rec[:8], PRAYERS].to_numpy(float)
    m = np.atleast_1d(np.asarray(minutes, dtype=float))
    d = m[:, None] - times[None, :]
    out = d[np.arange(len(m)), np.abs(d).argmin(axis=1)]
    return out if np.ndim(minutes) else float(out[0])


def us_jumuah_dist(rec, minutes, cam=None):
    """minutes from dhuhr on Friday (NaN on other days); cam given -> that camera's peak time instead of the adhan"""
    tbl = PRAYER_TIMES if cam is None else US_PEAK_TIMES[cam]
    m = np.atleast_1d(np.asarray(minutes, dtype=float))
    if pd.Timestamp(rec[:8]).dayofweek == 4:
        out = m - float(tbl.loc[rec[:8], "dhuhr"])
        if EXP_JW_CAP:                                            # item 5: stop counting at JW_CAP_MIN
            out = np.minimum(out, JW_CAP_MIN)
    elif EXP_SAT_FILL:                                            # item 7: Saturday noon and night get SAT_FILL
        out = np.where(m >= SAT_MORNING_END, SAT_FILL, np.nan)
    else:
        out = np.full(len(m), np.nan)
    return out if np.ndim(minutes) else float(out[0])


# ---------- item 12: usual minute-to-minute move of each camera (median over 10-minute blocks, log) ----------
def us_move(v):
    """mean absolute change from one minute to the next, in log1p (NaN if fewer than 3 values)"""
    v = np.log1p(np.asarray(v, dtype=float))
    v = v[np.isfinite(v)]
    return float(np.mean(np.abs(np.diff(v)))) if len(v) >= 3 else np.nan


US_VOL = {}
for us_c in ALL_CAMS:
    us_blocks = []
    for us_t in ALL_TABLES.values():
        if us_c in us_t.columns:
            us_s = us_t[us_c]
            for us_b in range(int(us_s.index.min()), int(us_s.index.max()) + 1, 10):
                us_blocks.append(us_move(us_s.reindex(range(us_b, us_b + 10)).to_numpy(float)))
    us_blocks = [b for b in us_blocks if np.isfinite(b)]
    US_VOL[us_c] = float(np.median(us_blocks)) if us_blocks else np.nan


# ---------- the wrappers: his function first, then our columns added ----------
if "_team_fc_frame" not in globals():                       # running this cell twice must not wrap twice
    _team_fc_frame, _team_hidden_extra = fc_frame, hidden_extra
    _team_hf_extra, _team_missing_extra = hf_extra, missing_extra
_us_closest_cache = {}


def fc_frame(tb, now, H):
    f = _team_fc_frame(tb, now, H)
    rec = tb.attrs["rec"]
    cams = list(f.index)
    if (rec, now) not in _us_closest_cache:
        _us_closest_cache[(rec, now)] = us_closest(tb, now)
    f["us_id_cam"] = [float(ALL_CAMS.index(c)) if c in ALL_CAMS else np.nan for c in cams]
    f["us_rf_closest"] = _us_closest_cache[(rec, now)].reindex(cams).to_numpy(float)
    cv = us_day_curve(rec).reindex(index=[now, now + H], columns=cams).to_numpy(float)
    f["us_cv_target"] = cv[1]
    f["us_cv_change"] = cv[1] - cv[0]
    if EXP_CHANGE_BOTH:                                          # item 4: only days seen at both minutes
        ch = [d_.reindex(index=[now, now + H], columns=cams).to_numpy(float) for d_ in us_days_smooth(rec).values()]
        if ch:
            ch = np.array([c_[1] - c_[0] for c_ in ch])
            f["us_cv_change"] = quiet(np.nanmedian, ch, axis=0)
    if EXP_JM_BLANK and pd.Timestamp(rec[:8]).dayofweek == 4:     # item 9: before jumuah, no prayer-time columns
        adh = float(PRAYER_TIMES.loc[rec[:8], "dhuhr"])
        if adh - JM_BEFORE_MIN <= now + H < adh:
            for c_ in f.columns:
                if c_ == "prayer_dist" or c_.startswith(("pd_", "ph_")):
                    f[c_] = np.nan
    f["us_cv_vs_last"] = cv[1] - f["log_last"].to_numpy(float)
    f["us_pt_prayer_cam"] = [us_prayer_dist(rec, now + H, c) if c in ALL_CAMS else np.nan for c in cams]
    f["us_pt_jumuah_cam"] = [us_jumuah_dist(rec, now + H, c) if c in ALL_CAMS else np.nan for c in cams]
    pc = id_pca(tb, now)
    for k in range(3):
        f[f"us_pca_{k + 1}"] = pc[k]
    return f


def hidden_extra(tb, cam, minutes):
    out = _team_hidden_extra(tb, cam, minutes)
    rec = tb.attrs["rec"]
    mins = np.asarray(minutes)
    v = np.array(grab(tb, mins, TRAIN_CAMS))
    v[:, TRAIN_CAMS.index(cam)] = np.nan
    ratio = us_ratio(rec, cam)
    for k, c in enumerate(TRAIN_CAMS):
        out[f"us_rf_est_{c}"] = np.log1p(quiet(np.multiply, ratio[k], v[:, k]))
    out["us_rf_ref"] = np.log1p(us_reference(rec, cam, v))
    out["us_cv_curve"] = us_curve_at(rec, cam, mins)
    out["us_cv_vs_ref"] = out["us_cv_curve"] - out["us_rf_ref"]
    out["us_pt_jumuah"] = us_jumuah_dist(rec, mins)
    out["us_cv_friwin"] = id_curve(rec, cam, mins, "friday windows")
    out["us_tm_minute"] = mins.astype(float)
    out["us_rf_h1_dev"], out["us_rf_h1_est"] = id_today(rec, cam, mins, v)
    esth = id_est_hour(rec, cam, mins, v)
    for k, c in enumerate(TRAIN_CAMS):
        out[f"us_rf_esth_{c}"] = esth[:, k]
    out["us_pt_p_win"], out["us_pt_in_win"] = id_clock(rec, mins)
    return out


def hf_extra(tb, cam, now, H):
    row = _team_hf_extra(tb, cam, now, H)
    rec = tb.attrs["rec"]
    w = np.array(grab(tb, range(now - 4, now + 1), TRAIN_CAMS))        # rows <= now only
    w[:, TRAIN_CAMS.index(cam)] = np.nan
    row["us_rf_ref"] = float(np.log1p(us_reference(rec, cam, last_valid(w)[None, :])[0]))
    row["us_cv_curve"] = float(us_curve_at(rec, cam, [now + H])[0])
    row["us_cv_vs_ref"] = row["us_cv_curve"] - row["us_rf_ref"]
    row["us_pt_jumuah"] = us_jumuah_dist(rec, now + H)
    row["us_cv_sameday"] = float(id_curve(rec, cam, [now + H], "same day")[0])
    return row


def us_est_from(tb, cam, minutes, start, end):
    """the same est_from_* values as the teammate's missing_X (ratio around the gap x the other camera)"""
    j = ALL_CAMS.index(cam)
    around = np.vstack([grab(tb, range(start - 5, start), ALL_CAMS), grab(tb, range(end + 1, end + 6), ALL_CAMS)])
    r = quiet(np.divide, around[:, [j]], around)
    r[~np.isfinite(r)] = np.nan
    ratio = quiet(np.nanmedian, r, axis=0)
    v = np.array(grab(tb, minutes, ALL_CAMS))
    v[:, j] = np.nan
    return pd.DataFrame({f"est_from_{c}": np.log1p(quiet(np.multiply, ratio[k], v[:, k])) for k, c in enumerate(ALL_CAMS)})


def us_closest_k(E, order, mins):
    """item 13: per minute, the estimates (people) of the CL_K closest cameras that have one at that minute, each first
    smoothed by a rolling median of CL_SMOOTH minutes inside the gap; 3 -> median, 2 -> mean, 1 -> itself; back to log"""
    srt = np.argsort(np.asarray(mins))
    est = []
    for o in order:
        col = f"est_from_{o}"
        if col in E.columns:
            v_ = np.expm1(E[col].to_numpy(float))
            if np.isfinite(v_).any():
                sm = np.full(len(v_), np.nan)
                sm[srt] = pd.Series(v_[srt]).rolling(CL_SMOOTH, center=True, min_periods=1).median().to_numpy()
                sm[~np.isfinite(v_)] = np.nan                       # a camera counts only where it has a value
                est.append(sm)
    out = np.full(len(E), np.nan)
    if not est:
        return out
    A = np.vstack(est)                                             # cameras in closeness order x minutes
    for i in range(A.shape[1]):
        col_ = A[:, i]
        top = col_[np.isfinite(col_)][:CL_K]
        if len(top):
            out[i] = np.log1p(max(float(np.median(top)), 0.0))
    return out


def missing_extra(tb, cam, minutes, start, end):
    out = _team_missing_extra(tb, cam, minutes, start, end)
    rec = tb.attrs["rec"]
    mins = np.asarray(minutes)
    with np.errstate(all="ignore"):
        out["us_rf_line"] = np.log1p(np.maximum(us_line(tb, cam, mins, start, end), 0))
    out["us_cv_curve"] = us_curve_at(rec, cam, mins)
    out["us_cv_vs_line"] = out["us_cv_curve"] - out["us_rf_line"]
    out["us_pt_jumuah"] = us_jumuah_dist(rec, mins)
    out["us_cv_friwin"] = id_curve(rec, cam, mins, "friday windows")
    out["us_pt_lift"] = id_lift(rec, cam, mins)
    E = us_est_from(tb, cam, mins, start, end)
    masked = tb.copy()
    masked.loc[start:end, cam] = np.nan                            # the gap is never seen
    us_order = id_closest_order(masked, cam)
    out["us_rf_closest"] = id_closest(E, us_order)
    if EXP_CL3:                                                  # item 13: median of the CL_K closest cameras, each smoothed
        out["us_rf_closest"] = us_closest_k(E, us_order, mins)
    if EXP_VOL_CHECK:                                            # item 12: a closest camera that shakes inside the gap
        c0 = next((o for o in us_order if f"est_from_{o}" in E.columns and np.isfinite(E[f"est_from_{o}"]).any()), None)
        if c0 is not None and c0 in tb.columns:
            mv = us_move(tb[c0].reindex(range(start, end + 1)).to_numpy(float))
            if np.isfinite(mv) and np.isfinite(US_VOL.get(c0, np.nan)) and mv > VOL_FACTOR * US_VOL[c0]:
                out["us_rf_closest"] = out["us_rf_line"].to_numpy(float)
    cam_ids = np.full(len(mins), ALL_CAMS.index(cam))
    out["us_rf_weighted"] = id_weighted(E, cam_ids, US_MIS_W) if US_MIS_W is not None else np.nan
    if EXP_MID:                                                  # item 10: mean in PEOPLE (the error is in people), then log
        a_, b_ = np.expm1(out["us_rf_line"].to_numpy(float)), np.expm1(np.asarray(out["us_rf_closest"], dtype=float))
        out["us_rf_mid"] = np.log1p(quiet(np.nanmean, np.vstack([a_, b_]), axis=0))
    return out


if "US_MIS_W" not in globals():
    US_MIS_W = None                                                 # weights of the weighted estimate (cell ADDED 2/4)
print(f"our us_ columns ready ({time.time() - us_t0:.0f}s); crowd-peak delays learned:", len(US_OFFSET))


# ==================== ITEM 2 (in the training cell, after KINDS is built) ====================
if EXP_UPWEIGHT:                                                  # item 2: big changes after now weigh more
    uw_base = KINDS["forecast"]["base"]
    uw_now, uw_then = np.expm1(uw_base), np.expm1(uw_base + KINDS["forecast"]["y"])
    uw_big = (np.abs(uw_then - uw_now) >= UW_MIN_PEOPLE) & (np.abs(uw_then - uw_now) >= UW_PCT * np.maximum(uw_now, 1.0))
    KINDS["forecast"]["w"] = KINDS["forecast"]["w"] * np.where(uw_big, UW_FACTOR, 1.0)
    print(f"item 2: {uw_big.mean():.1%} of the forecast training rows weigh x{UW_FACTOR}")


# ==================== ITEM 11 and the after-model steps (last cell) ====================
def exp_mix(pred, line, w):
    """item 11: missing = w * ours + (1 - w) * line (ours where the line is unknown)"""
    o = pred.loc[exp_ids["missing"]].to_numpy(float)
    ln = line.reindex(exp_ids["missing"]).to_numpy(float)
    return pd.Series(np.maximum(np.where(np.isfinite(ln), w * o + (1 - w) * ln, o), 0), index=exp_ids["missing"])


def exp_post(pred, k, w, sc, line, ref):
    """after the model: missing = w * ours + (1 - w) * line;  other types = w * ours + (1 - w) * reference; then x sc"""
    if k == "missing":
        out = exp_mix(pred, line, w)
    else:
        o = pred.reindex(exp_ids[k]).to_numpy(float)
        r = ref.reindex(exp_ids[k]).to_numpy(float)
        out = pd.Series(np.where(np.isfinite(r), w * o + (1 - w) * r, o), index=exp_ids[k])
    return (out * sc).clip(lower=0)


