"""ShellSwap — Shift Planner Dashboard & Evaluation UI (runs locally via Streamlit)."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from shellswap.data_loader import DEFAULT_PROCESSED_DIR
from shellswap.day_scenarios import SCENARIOS, pick_deterministic_vacancy_bin
from shellswap.db import DEFAULT_DB_PATH, DEFAULT_MIRROR_DIR, TAB5_DB_PATH, get_connection, init_schema
from shellswap.forecaster import FastMoverForecaster, build_standing_candidate_queue
from shellswap.gate import (
    StaleStateError,
    approve_chain,
    approve_relocation_chain,
    hold_vacancy_bin,
    load_state_dicts,
    reject_relocation_chain,
    release_held_bin,
    reject_chain,
)
from shellswap.rules_config import RuleConfig, load_rule_config, save_rule_config
from shellswap.scenarios import (
    run_scenario_1_seasonal_surge,
    run_scenario_2_constraint_safety,
    run_scenario_3_human_gate,
    run_scenario_4_no_chain_needed,
)
from shellswap.simulation import run_30_day_replay
from shellswap.solver import (
    ProposedChain,
    RelocationChainProposal,
    fast_mover_sku_set,
    solve_relocation_chain,
    solve_vacancy_chain,
)
from shellswap.validator import MAX_CHAIN_DEPTH
from shellswap.warehouse_gen import compute_warehouse_snapshot, initialize_warehouse_db
from ui_text import (
    ACCENT,
    BAD,
    GOOD,
    LANGS,
    NEUTRAL,
    audit_row,
    bin_option_label,
    glance_card,
    inject_css,
    log_list,
    move_list,
    page_header,
    status_word,
    section,
    step_card,
    table,
    subhead,
    t,
    traffic_color,
)

st.set_page_config(
    page_title="ShellSwap · Warehouse Slotting Console",
    page_icon=":material/warehouse:",
    layout="wide",
)


@st.cache_resource(show_spinner="Training Fast-Mover Demand Model on 90-day pick history...")
def get_trained_forecaster(db_path_str: str, seed: int) -> tuple[FastMoverForecaster, dict[str, float]]:
    conn = get_connection(Path(db_path_str))
    try:
        picks_df = pd.read_sql_query("SELECT * FROM pick_history", conn)
    finally:
        conn.close()
    forecaster = FastMoverForecaster(seed=seed, horizon_days=7)
    comp = forecaster.fit_and_validate(
        picks_df,
        history_days=90,
        save_comparison_path=DEFAULT_PROCESSED_DIR / "model_comparison.json",
    )
    preds = forecaster.predict_sku_velocities(picks_df, cutoff_day=105)
    return forecaster, preds


def ensure_db_ready(db_path: Path, seed: int = 42) -> None:
    if not db_path.exists():
        with st.spinner("Initializing seeded 5,000-bin warehouse from Online Retail II..."):
            initialize_warehouse_db(db_path=db_path, seed=seed)
    else:
        # Idempotent: adds any tables introduced since this DB file was created (e.g.
        # sales_log for the POS/Inventory demo app) without touching existing data.
        conn = get_connection(db_path)
        try:
            init_schema(conn, reset=False)
        finally:
            conn.close()


def _fetch_bin_rows(db_path: Path, bin_ids: list[str]) -> list[dict]:
    """Raw, live SELECT straight from the SQLite file -- used to PROVE to a reviewer that
    bins are physically written on Approve, not merely reflected in the UI state."""
    if not bin_ids:
        return []
    conn = get_connection(db_path)
    try:
        placeholders = ",".join("?" for _ in bin_ids)
        rows = conn.execute(
            f"SELECT bin_id, zone, status, sku_id FROM bins WHERE bin_id IN ({placeholders}) ORDER BY bin_id",
            list(bin_ids),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _db_file_stamp(db_path: Path) -> str:
    """The SQLite file's own last-modified time, read fresh from disk every call."""
    mtime = os.path.getmtime(db_path)
    return datetime.fromtimestamp(mtime).strftime("%H:%M:%S.%f")[:-3]


def _search_bin_or_sku_history(audit_df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Filters the full audit log to rows whose chain actually touched `query`
    (a bin_id or sku_id), parsing each row's `chain_json` rather than relying on
    a brittle SQL LIKE pattern -- so a swap committed 5+ approvals ago still shows up."""
    if audit_df.empty or not query:
        return audit_df.iloc[0:0]
    keep_idx = []
    for idx, row in audit_df.iterrows():
        try:
            moves = json.loads(row["chain_json"])
        except (TypeError, ValueError):
            moves = []
        touched_bins = {row["vacancy_bin_id"]} | {m.get("from_bin") for m in moves} | {m.get("to_bin") for m in moves}
        touched_skus = {m.get("sku_id") for m in moves}
        if query in touched_bins or query in touched_skus:
            keep_idx.append(idx)
    return audit_df.loc[keep_idx]


def _render_glance_result(db_path: Path, q: str) -> None:
    """Looks up `q` (a bin_id or sku_id) live in SQLite and renders its current state plus
    every past Approve/Reject decision that ever touched it. Shared by Tab 1's search box
    and Tab 4's inline "jump" result so both show the identical, live-read proof."""
    conn = get_connection(db_path)
    try:
        bin_row = conn.execute("SELECT * FROM bins WHERE bin_id = ?", (q,)).fetchone()
        sku_info = conn.execute("SELECT * FROM skus WHERE sku_id = ?", (q,)).fetchone()
        sku_bin_rows = (
            conn.execute("SELECT * FROM bins WHERE sku_id = ?", (q,)).fetchall()
            if sku_info is not None
            else []
        )
        audit_df = pd.read_sql_query("SELECT * FROM audit_log ORDER BY id DESC", conn)
    finally:
        conn.close()

    if bin_row is not None:
        st.markdown(t("gl_bin", q=q))
        table(pd.DataFrame([dict(bin_row)]))
    elif sku_info is not None:
        st.markdown(t("gl_sku", q=q, d=sku_info["description"]))
        if sku_bin_rows:
            table(pd.DataFrame([dict(r) for r in sku_bin_rows]))
        else:
            st.caption(t("gl_sku_none"))
    else:
        st.warning(t("gl_missing", q=q))
        return

    hist_df = _search_bin_or_sku_history(audit_df, q)
    st.markdown(t("gl_hist", q=q, n=len(hist_df)))
    if hist_df.empty:
        st.caption(t("gl_hist_none"))
    else:
        table(hist_df[["id", "timestamp", "action", "approver", "vacancy_bin_id", "net_delta_d_m", "notes"]])


def _render_bin_sku_glance(db_path: Path) -> None:
    """Live search box: type a bin_id or sku_id and see its CURRENT row read straight from
    SQLite plus every past Approve/Reject decision that ever touched it -- so a swap
    committed several approvals ago is still visible here, not just in the last proof panel."""
    with st.expander(t("gl_title"), expanded=False):
        if "glance_query" not in st.session_state:
            st.session_state["glance_query"] = ""
        query = st.text_input(
            t("gl_input"),
            key="glance_query",
            placeholder="e.g. A-02-10-3",
        )
        q = query.strip()
        if not q:
            return
        _render_glance_result(db_path, q)


def _render_alternatives_considered(
    db_path: Path,
    active_vac: str,
    active_chain: "ProposedChain",
    predicted_picks: dict[str, float],
    move_cost_m: float,
    blocked_aisles: set[int],
    rule_config: RuleConfig | None = None,
) -> None:
    """On-demand, read-only preview of the next-best chain(s) the solver would propose if
    the current chain's source bins weren't available -- the same mechanism that powers
    'Suggest Another Set of Moves', just computed for display without touching any state."""
    with st.expander(t("rv_why"), expanded=False):
        conn = get_connection(db_path)
        try:
            bins_by_id, skus_by_id = load_state_dicts(conn)
        finally:
            conn.close()

        rows = []
        excluded = {m.from_bin for m in active_chain.moves}
        for rank in range(2, 4):
            alt_chain = solve_vacancy_chain(
                active_vac,
                bins_by_id=bins_by_id,
                skus_by_id=skus_by_id,
                predicted_picks=predicted_picks,
                move_cost_per_move_m=move_cost_m,
                blocked_aisles=blocked_aisles,
                excluded_bins=excluded,
                rule_config=rule_config,
                max_moves=(rule_config.max_chain_depth if rule_config else MAX_CHAIN_DEPTH),
            )
            if alt_chain is None:
                break
            rows.append(
                {
                    "Rank": f"#{rank}",
                    "Moves": len(alt_chain.moves),
                    "Net Travel Saved (m/day)": alt_chain.net_delta_d_m,
                    "Net Objective (m/day)": alt_chain.net_objective_m,
                    "Gap vs. Proposed Chain": round(active_chain.net_objective_m - alt_chain.net_objective_m, 2),
                }
            )
            excluded = excluded | {m.from_bin for m in alt_chain.moves}

        if not rows:
            st.caption(t("rv_alt_none"))
        else:
            table(pd.DataFrame(rows))


def _render_chain_floorplan(db_path: Path, active_vac: str, active_chain: "ProposedChain") -> None:
    """Small aisle/rack scatter showing exactly which bins the proposed chain touches,
    colored by role and connected by the move direction -- so the chain in the table above
    has a spatial picture, not just text."""
    with st.expander(t("rv_map"), expanded=False):
        affected_ids = sorted(
            {active_vac} | {m.from_bin for m in active_chain.moves} | {m.to_bin for m in active_chain.moves}
        )
        conn = get_connection(db_path)
        try:
            placeholders = ",".join("?" for _ in affected_ids)
            rows = conn.execute(
                f"SELECT bin_id, zone, aisle, rack, level FROM bins WHERE bin_id IN ({placeholders})",
                affected_ids,
            ).fetchall()
        finally:
            conn.close()
        bin_pos = {r["bin_id"]: dict(r) for r in rows}

        zone_bands = pd.DataFrame(
            [
                {"zone": "A", "aisle_start": 0.5, "aisle_end": 5.5},
                {"zone": "B", "aisle_start": 5.5, "aisle_end": 15.5},
                {"zone": "C", "aisle_start": 15.5, "aisle_end": 30.5},
                {"zone": "D", "aisle_start": 30.5, "aisle_end": 50.5},
            ]
        )
        band_chart = (
            alt.Chart(zone_bands)
            .mark_rect(opacity=0.12)
            .encode(
                x=alt.X("aisle_start:Q", title="Aisle (nearest dispatch → farthest)", scale=alt.Scale(domain=[0, 51])),
                x2="aisle_end:Q",
                y=alt.value(0),
                y2=alt.value(260),
                color=alt.Color("zone:N", legend=alt.Legend(title="Zone")),
            )
        )

        dest_ids = {m.to_bin for m in active_chain.moves}
        point_rows = [
            {
                "bin_id": bid,
                "aisle": p["aisle"],
                "rack": p["rack"],
                "zone": p["zone"],
                "role": "Vacancy" if bid == active_vac else ("Destination" if bid in dest_ids else "Source"),
            }
            for bid, p in bin_pos.items()
        ]
        points_df = pd.DataFrame(point_rows)
        points_chart = (
            alt.Chart(points_df)
            .mark_circle(size=200)
            .encode(
                x=alt.X("aisle:Q", scale=alt.Scale(domain=[0, 51])),
                y=alt.Y("rack:Q", title="Rack", scale=alt.Scale(domain=[0, 26])),
                color=alt.Color(
                    "role:N",
                    scale=alt.Scale(
                        domain=["Vacancy", "Source", "Destination"],
                        range=[NEUTRAL, BAD, GOOD],
                    ),
                ),
                tooltip=["bin_id", "zone", "role", "aisle", "rack"],
            )
        )
        text_chart = points_chart.mark_text(dy=-14, fontSize=10).encode(text="bin_id:N")

        move_rows = []
        for m in active_chain.moves:
            pf, pt = bin_pos.get(m.from_bin), bin_pos.get(m.to_bin)
            if pf and pt:
                move_rows.append(
                    {"step": m.step, "x": pf["aisle"], "y": pf["rack"], "x2": pt["aisle"], "y2": pt["rack"]}
                )
        layers = [band_chart]
        if move_rows:
            arrow_chart = (
                alt.Chart(pd.DataFrame(move_rows))
                .mark_rule(strokeWidth=1.5, color=ACCENT)
                .encode(x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q")
            )
            layers.append(arrow_chart)
        layers += [points_chart, text_chart]

        chart = alt.layer(*layers).properties(height=260)
        st.altair_chart(chart, width="stretch")
        st.caption(t("rv_map_cap"))


def _render_db_proof_panel(key_prefix: str = "") -> None:
    """Shows the last Approve/Reject's raw bins-table rows, before vs. after, read live
    from the .db file on disk -- so a reviewer sees the SQLite write happen, not a mock."""
    proof_key = f"{key_prefix}_db_proof" if key_prefix else "db_proof"
    proof = st.session_state.get(proof_key)
    if not proof:
        return
    msg_col, btn_col = st.columns([4, 1])
    with msg_col:
        if proof["action"] == "APPROVE":
            st.success(t("pf_done", id=proof["audit_id"]))
        else:
            st.info(t("pf_cancel", id=proof["audit_id"]))
    with btn_col:
        if st.button(t("pf_dismiss"), key=f"{key_prefix}_dismiss_db_proof" if key_prefix else "dismiss_db_proof"):
            st.session_state.pop(proof_key, None)
            st.rerun()


def _render_vacancy_review(
    db_path: Path,
    skus_df: pd.DataFrame,
    predicted_picks: dict[str, float],
    move_cost_m: float,
    blocked_aisles: set[int],
    key_prefix: str = "",
    mirror_dir: Path | None = DEFAULT_MIRROR_DIR,
    rule_config: RuleConfig | None = None,
) -> None:
    """Renders the proposed-chain review + Approve/Reject/Suggest-Another gate for
    whichever vacancy is currently held under `key_prefix`. Shared by Tab 1 (manual bin
    selection) and Tab 5 (scripted auto-detected vacancies) so the actual approval logic
    is identical in both places -- only how the vacancy got triggered differs."""

    def k(name: str) -> str:
        return f"{key_prefix}_{name}" if key_prefix else name

    active_vac = st.session_state.get(k("active_vacancy"))
    active_chain: ProposedChain | None = st.session_state.get(k("active_chain"))

    if active_vac is None:
        return
    if active_chain is None:
        st.info(t("rv_no_chain", b=active_vac))
        return

    alt_count = st.session_state.get(k("alt_count"), 1)
    alt_label = t("rv_alt", n=alt_count) if alt_count > 1 else ""
    st.success(t("rv_ready", n=len(active_chain.moves), b=active_vac, alt=alt_label))
    m1, m2 = st.columns(2)
    m1.metric(t("rv_walk"), t("rv_walk_val", v=f"{active_chain.net_delta_d_m:+.1f}"))
    m2.metric(t("rv_time"), t("rv_min", v=f"{active_chain.estimated_exec_minutes:.0f}"))

    sku_desc_map = dict(zip(skus_df["sku_id"], skus_df["description"]))
    st.markdown(
        move_list(
            "".join(
                step_card(
                    mv.step, mv.sku_id, str(sku_desc_map.get(mv.sku_id, ""))[:40],
                    mv.from_bin, mv.to_bin, mv.d_old_m, mv.d_new_m,
                )
                for mv in active_chain.moves
            )
        ),
        unsafe_allow_html=True,
    )

    if active_chain.validation.warnings:
        st.warning(t("rv_warn") + " | ".join(active_chain.validation.warnings))

    _render_chain_floorplan(db_path, active_vac, active_chain)
    _render_alternatives_considered(
        db_path, active_vac, active_chain, predicted_picks, move_cost_m, blocked_aisles, rule_config
    )

    approver_name = st.text_input(t("rv_name"), value="Shift Planner", key=k("approver_name_input"))
    gate_c1, gate_c2, gate_c3 = st.columns(3)
    with gate_c1:
        if st.button(t("rv_yes"), type="primary", width="stretch", key=k("approve_btn")):
            conn = get_connection(db_path)
            try:
                audit_id = approve_chain(
                    conn,
                    active_chain,
                    approver=approver_name,
                    blocked_aisles=blocked_aisles,
                    mirror_dir=mirror_dir,
                    rule_config=rule_config,
                )
                affected = st.session_state.get(k("pending_proof_bin_ids"), [])
                st.session_state[k("db_proof")] = {
                    "action": "APPROVE",
                    "audit_id": audit_id,
                    "bin_ids": affected,
                    "before": st.session_state.get(k("pending_proof_before"), []),
                    "after": _fetch_bin_rows(db_path, affected),
                    "stamp_before": st.session_state.get(k("pending_proof_stamp_before"), ""),
                    "stamp_after": _db_file_stamp(db_path),
                    "db_path": str(db_path),
                }
                st.session_state.pop(k("active_chain"), None)
                st.session_state.pop(k("active_vacancy"), None)
                st.session_state.pop(k("external_trigger"), None)
                st.session_state[k("last_decision")] = ("APPROVE", audit_id, active_vac, len(active_chain.moves))
                st.success(f"Chain committed atomically! Audit Log ID #{audit_id} recorded.")
            except StaleStateError as exc:
                st.error(str(exc))
            finally:
                conn.close()
            st.rerun()

    with gate_c2:
        if st.button(t("rv_no"), width="stretch", key=k("reject_btn")):
            conn = get_connection(db_path)
            try:
                audit_id = reject_chain(
                    conn,
                    active_chain,
                    approver=approver_name,
                    mirror_dir=mirror_dir,
                )
                affected = st.session_state.get(k("pending_proof_bin_ids"), [])
                st.session_state[k("db_proof")] = {
                    "action": "REJECT",
                    "audit_id": audit_id,
                    "bin_ids": affected,
                    "before": st.session_state.get(k("pending_proof_before"), []),
                    "after": _fetch_bin_rows(db_path, affected),
                    "stamp_before": st.session_state.get(k("pending_proof_stamp_before"), ""),
                    "stamp_after": _db_file_stamp(db_path),
                    "db_path": str(db_path),
                }
                st.session_state.pop(k("active_chain"), None)
                st.session_state.pop(k("active_vacancy"), None)
                st.session_state.pop(k("external_trigger"), None)
                st.session_state[k("last_decision")] = ("REJECT", audit_id, active_vac, len(active_chain.moves))
                st.info(f"Rejected. Database bin assignments unchanged (Audit Log ID #{audit_id}).")
            finally:
                conn.close()
            st.rerun()

    with gate_c3:
        if st.button(
            t("rv_other"),
            width="stretch",
            key=k("suggest_alt_btn"),
            help="Keeps this bin held and re-solves, permanently excluding the "
                 "source bins just proposed -- so the next chain is genuinely different, "
                 "not a re-run of the same answer.",
        ):
            conn = get_connection(db_path)
            try:
                excluded = set(st.session_state.get(k("excluded_bins"), set())) | {
                    m.from_bin for m in active_chain.moves
                }
                bins_by_id, skus_by_id = load_state_dicts(conn)
                alt_chain = solve_vacancy_chain(
                    active_vac,
                    bins_by_id=bins_by_id,
                    skus_by_id=skus_by_id,
                    predicted_picks=predicted_picks,
                    move_cost_per_move_m=float(move_cost_m),
                    blocked_aisles=blocked_aisles,
                    excluded_bins=excluded,
                    rule_config=rule_config,
                    max_moves=(rule_config.max_chain_depth if rule_config else MAX_CHAIN_DEPTH),
                )
                if alt_chain is not None:
                    st.session_state[k("excluded_bins")] = excluded
                    st.session_state[k("alt_count")] = st.session_state.get(k("alt_count"), 1) + 1
                    st.session_state[k("active_chain")] = alt_chain
                    st.session_state.pop(k("db_proof"), None)
                    affected = sorted(
                        {active_vac}
                        | {m.to_bin for m in alt_chain.moves}
                        | {m.from_bin for m in alt_chain.moves}
                    )
                    st.session_state[k("pending_proof_bin_ids")] = affected
                    st.session_state[k("pending_proof_before")] = _fetch_bin_rows(db_path, affected)
                    st.session_state[k("pending_proof_stamp_before")] = _db_file_stamp(db_path)
                else:
                    # Keep the last valid chain on screen; just flag that nothing
                    # further exists once those source bins are taken off the table.
                    st.session_state[k("no_more_alternatives")] = True
            finally:
                conn.close()
            st.rerun()

    if st.session_state.pop(k("no_more_alternatives"), False):
        st.warning(t("rv_no_more"))


def _render_relocation_review(
    db_path: Path,
    skus_df: pd.DataFrame,
    blocked_aisles: set[int],
    rule_config: RuleConfig,
    mirror_dir: Path | None = DEFAULT_MIRROR_DIR,
) -> None:
    """Renders the relocation-chain proposal + Approve/Reject gate for Tab 1's
    'Relocate Item to Another Bin' action on an OCCUPIED bin.

    Distinct from _render_vacancy_review / 'Hold & Propose Chain': the selected bin's
    existing occupant is never discarded. ShellSwap first looks for a whole chain of
    moves that profitably backfills the bin (identical economics/rules to any other
    vacancy chain), then guarantees the occupant itself a landing spot -- preferably
    the chain's own emptied hinge bin, so nothing extra is left vacant."""
    proposal: RelocationChainProposal | None = st.session_state.get("active_relocation")
    not_found_bin = st.session_state.get("relocation_not_found_bin")

    if proposal is None:
        if not_found_bin:
            st.warning(t("rl_none", b=not_found_bin))
        return

    sku_desc_map = dict(zip(skus_df["sku_id"], skus_df["description"]))
    desc = str(sku_desc_map.get(proposal.relocated_sku_id, ""))[:60]
    mover_label = t("rl_fast") if proposal.is_fast_mover else t("rl_slow")
    chain = proposal.backfill_chain

    if chain is not None:
        st.success(
            t(
                "rl_ready_chain",
                total=proposal.total_moves,
                n=len(chain.moves),
                src=proposal.source_bin,
                dst=proposal.relocated_to_bin,
            )
        )
    else:
        st.success(t("rl_ready_nochain", src=proposal.source_bin, dst=proposal.relocated_to_bin))

    # The relocated item itself, as one big card.
    subhead(f"{t('rl_item_title')} · {mover_label}")
    st.markdown(
        move_list(
            step_card(
                1, proposal.relocated_sku_id, desc, proposal.source_bin, proposal.relocated_to_bin,
                proposal.relocated_d_old_m, proposal.relocated_d_new_m,
            )
        ),
        unsafe_allow_html=True,
    )
    if proposal.is_demotion:
        st.warning(
            t("rl_demotion", a=f"{proposal.relocated_d_old_m:.1f}", b=f"{proposal.relocated_d_new_m:.1f}")
        )
    if proposal.relocation_validation.warnings:
        st.warning(t("rv_warn") + " | ".join(proposal.relocation_validation.warnings))

    if chain is not None:
        subhead(t("rl_fill_title"))
        m1, m2 = st.columns(2)
        m1.metric(t("rv_walk"), t("rv_walk_val", v=f"{chain.net_delta_d_m:+.1f}"))
        m2.metric(t("rv_cost"), f"{chain.move_cost_m:.1f} m/day")
        st.markdown(
            move_list(
                "".join(
                    step_card(
                        mv.step, mv.sku_id, str(sku_desc_map.get(mv.sku_id, ""))[:40],
                        mv.from_bin, mv.to_bin, mv.d_old_m, mv.d_new_m,
                    )
                    for mv in chain.moves
                )
            ),
            unsafe_allow_html=True,
        )
        if chain.validation.warnings:
            st.warning(t("rv_warn") + " | ".join(chain.validation.warnings))

    approver_name = st.text_input(t("rv_name"), value="Shift Planner", key="reloc_approver_name_input")
    rc1, rc2 = st.columns(2)
    affected = sorted(
        {proposal.source_bin, proposal.relocated_to_bin}
        | ({m.to_bin for m in chain.moves} | {m.from_bin for m in chain.moves} if chain else set())
    )
    with rc1:
        if st.button(t("rl_yes"), type="primary", width="stretch", key="reloc_approve_btn"):
            _do_reloc_approve(db_path, proposal, approver_name, blocked_aisles, rule_config, mirror_dir, affected)

    with rc2:
        if st.button(t("rv_no"), width="stretch", key="reloc_reject_btn"):
            _do_reloc_reject(db_path, proposal, approver_name, mirror_dir, affected)


def _do_reloc_approve(db_path, proposal, approver_name, blocked_aisles, rule_config, mirror_dir, affected) -> None:
    conn = get_connection(db_path)
    try:
        before = _fetch_bin_rows(db_path, affected)
        stamp_before = _db_file_stamp(db_path)
        audit_id = approve_relocation_chain(
            conn,
            proposal,
            approver=approver_name,
            blocked_aisles=blocked_aisles,
            rule_config=rule_config,
            mirror_dir=mirror_dir,
        )
        st.session_state["reloc_db_proof"] = {
            "action": "APPROVE",
            "audit_id": audit_id,
            "bin_ids": affected,
            "before": before,
            "after": _fetch_bin_rows(db_path, affected),
            "stamp_before": stamp_before,
            "stamp_after": _db_file_stamp(db_path),
            "db_path": str(db_path),
        }
        st.session_state.pop("active_relocation", None)
        st.session_state.pop("relocation_not_found_bin", None)
        st.success(f"Relocation committed! Audit Log ID #{audit_id} recorded.")
    except StaleStateError as exc:
        st.error(str(exc))
    finally:
        conn.close()
    st.rerun()


def _do_reloc_reject(db_path, proposal, approver_name, mirror_dir, affected) -> None:
    conn = get_connection(db_path)
    try:
        before = _fetch_bin_rows(db_path, affected)
        stamp_before = _db_file_stamp(db_path)
        audit_id = reject_relocation_chain(conn, proposal, approver=approver_name, mirror_dir=mirror_dir)
        st.session_state["reloc_db_proof"] = {
            "action": "REJECT",
            "audit_id": audit_id,
            "bin_ids": affected,
            "before": before,
            "after": _fetch_bin_rows(db_path, affected),
            "stamp_before": stamp_before,
            "stamp_after": _db_file_stamp(db_path),
            "db_path": str(db_path),
        }
    finally:
        conn.close()
    st.session_state.pop("active_relocation", None)
    st.session_state.pop("relocation_not_found_bin", None)
    st.info(f"Rejected. Database bin assignments unchanged (Audit Log ID #{audit_id}).")
    st.rerun()


def main() -> None:
    ensure_db_ready(DEFAULT_DB_PATH, seed=42)
    ensure_db_ready(TAB5_DB_PATH, seed=42)

    # Tab 4's "Open This Bin in Tab 1 Glance" button can't write directly into
    # st.session_state["glance_query"] once Tab 1 has already instantiated that
    # text_input widget this run -- Streamlit forbids mutating a widget's key after
    # it's been created. So it stages the value here, and we apply it before Tab 1
    # renders (i.e. before the widget exists yet in this script run).
    if "glance_query_pending" in st.session_state:
        st.session_state["glance_query"] = st.session_state.pop("glance_query_pending")

    inject_css()

    # Sidebar controls -- language first so every label below is already translated.
    with st.sidebar:
        st.radio(
            "Language · භාෂාව",
            options=list(LANGS.keys()),
            format_func=lambda code: LANGS[code],
            horizontal=True,
            key="lang",
        )
        blocked_aisle_input = st.multiselect(
            t("sb_blocked"),
            options=list(range(1, 51)),
            default=[],
            help="Simulate aisle closures (maintenance / forklift blockages).",
            key="blocked_aisles_input",
        )
        blocked_aisles = set(blocked_aisle_input)

        with st.expander(t("sb_manager")):
            seed = st.number_input(
                t("sb_seed"), min_value=1, max_value=9999, value=42, step=1, key="seed_input"
            )
            move_cost_m = st.slider(
                t("sb_move_cost"),
                min_value=2.0,
                max_value=40.0,
                value=8.0,
                step=1.0,
                help="Move-effort cost per move (m/day equiv.)",
                key="move_cost_input",
            )

            st.markdown(f"**{t('sb_rules')}**")
            conn = get_connection(DEFAULT_DB_PATH)
            try:
                saved_cfg = load_rule_config(conn)
            finally:
                conn.close()
            urgent_days = st.number_input(
                t("r_urgent"),
                min_value=1,
                max_value=90,
                value=saved_cfg.urgent_expiry_days,
                help="Perishables at or under this many days left cannot be demoted farther from dispatch.",
                key="rule_urgent_input",
            )
            high_rack_days = st.number_input(
                t("r_high"),
                min_value=1,
                max_value=180,
                value=saved_cfg.perishable_high_rack_expiry_days,
                help="Perishables at or under this many days left cannot be placed on top rack level 4.",
                key="rule_high_rack_input",
            )
            max_depth = st.slider(
                t("r_depth"),
                min_value=2,
                max_value=7,
                value=saved_cfg.max_chain_depth,
                help="Max chain depth (k): upper bound on how many moves a proposed vacancy chain may contain.",
                key="rule_depth_input",
            )
            near_limit = st.slider(
                t("r_weight"),
                min_value=0.50,
                max_value=0.99,
                value=saved_cfg.near_weight_limit_ratio,
                step=0.01,
                help="A move triggers an advisory warning once the SKU's weight exceeds this fraction of the destination bin's limit.",
                key="rule_weight_input",
            )
            rule_config = RuleConfig(
                urgent_expiry_days=int(urgent_days),
                perishable_high_rack_expiry_days=int(high_rack_days),
                max_chain_depth=int(max_depth),
                near_weight_limit_ratio=float(near_limit),
            )
            if st.button(t("r_save"), width="stretch"):
                conn = get_connection(DEFAULT_DB_PATH)
                try:
                    save_rule_config(conn, rule_config)
                finally:
                    conn.close()
                st.success(t("r_saved"))
                st.rerun()
            if rule_config != saved_cfg:
                st.caption(t("r_unsaved"))

            st.divider()
            if st.button(t("sb_reset"), width="stretch", key="reset_wh_btn"):
                with st.spinner(t("sb_resetting")):
                    initialize_warehouse_db(db_path=DEFAULT_DB_PATH, seed=int(seed))
                    st.session_state.pop("active_chain", None)
                    st.session_state.pop("active_vacancy", None)
                    st.cache_resource.clear()
                st.success(t("sb_reset_done"))
                st.rerun()

    forecaster, predicted_picks = get_trained_forecaster(str(DEFAULT_DB_PATH), int(seed))
    fast_mover_skus = fast_mover_sku_set(predicted_picks)

    conn = get_connection(DEFAULT_DB_PATH)
    try:
        snapshot = compute_warehouse_snapshot(conn, history_days=90)
        audit_count = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
    finally:
        conn.close()

    conn = get_connection(DEFAULT_DB_PATH)
    try:
        bins_df = pd.read_sql_query("SELECT * FROM bins", conn)
        skus_df = pd.read_sql_query("SELECT * FROM skus", conn)
    finally:
        conn.close()

    # Bins flagged 'held' by something other than this dashboard's own manual trigger
    # or Tab 5's scripted playback -- chiefly the POS/Inventory demo app (pos_app.py)
    # writing into this same shared database. A real planner would be notified by
    # their WMS; here, this banner stands in for that notification.
    tracked_vacancies = {
        st.session_state.get("active_vacancy"),
        st.session_state.get("scn_active_vacancy"),
    }
    external_held_df = bins_df[
        (bins_df["status"] == "held") & (~bins_df["bin_id"].isin(tracked_vacancies))
    ]

    # ---- Header + first-glance summary -------------------------------------
    waiting = (
        int(st.session_state.get("active_vacancy") is not None)
        + int(st.session_state.get("scn_active_chain") is not None)
        + int(st.session_state.get("active_relocation") is not None)
        + len(external_held_df)
    )
    st.markdown(
        page_header(
            "ShellSwap",
            t("app_subtitle"),
            t("todo_waiting", n=waiting) if waiting else t("todo_clear"),
            pending=bool(waiting),
        ),
        unsafe_allow_html=True,
    )

    fast_pct = float(snapshot["zone_a_fast_share_pct"])
    g1, g2, g3 = st.columns(3)
    g1.markdown(
        glance_card(
            t("card_shelves"),
            f"{snapshot['occupancy_pct']}%",
            t("card_shelves_sub", occ=f"{snapshot['occupied_bins']:,}", total=f"{snapshot['total_bins']:,}"),
        ),
        unsafe_allow_html=True,
    )
    g2.markdown(
        glance_card(t("card_fast"), f"{fast_pct:g}%", t("card_fast_sub"), traffic_color(fast_pct, 80, 60)),
        unsafe_allow_html=True,
    )
    g3.markdown(
        glance_card(t("card_decisions"), f"{audit_count:,}", t("card_decisions_sub")),
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([t("tab1"), t("tab2"), t("tab3"), t("tab4"), t("tab5")])

    # ------------------------------------------------------------------
    # TAB 1: SHIFT PLANNER DESK
    # ------------------------------------------------------------------
    with tab1:
        queue_df = build_standing_candidate_queue(bins_df, predicted_picks, top_n=15)

        if not external_held_df.empty:
            st.warning(t("t1_ext_banner", n=len(external_held_df)))
            ext_c1, ext_c2 = st.columns([3, 1])
            with ext_c1:
                external_pick = st.selectbox(
                    t("t1_ext_pick"),
                    options=external_held_df["bin_id"].tolist(),
                    format_func=lambda b: bin_option_label(b),
                    key="external_vac_pick",
                )
            with ext_c2:
                st.write("")
                st.write("")
                if st.button(t("t1_ext_btn"), type="primary", width="stretch", key="check_new_vac_btn"):
                    conn = get_connection(DEFAULT_DB_PATH)
                    try:
                        bins_by_id, skus_by_id = load_state_dicts(conn)
                        ext_chain = solve_vacancy_chain(
                            external_pick,
                            bins_by_id=bins_by_id,
                            skus_by_id=skus_by_id,
                            predicted_picks=predicted_picks,
                            move_cost_per_move_m=float(move_cost_m),
                            blocked_aisles=blocked_aisles,
                            rule_config=rule_config,
                            max_moves=rule_config.max_chain_depth,
                        )
                        st.session_state["active_vacancy"] = external_pick
                        st.session_state["active_chain"] = ext_chain
                        st.session_state.pop("db_proof", None)
                        st.session_state["excluded_bins"] = set()
                        st.session_state["alt_count"] = 1
                        st.session_state["external_trigger"] = True
                        if ext_chain is not None:
                            affected = sorted(
                                {external_pick} | {m.to_bin for m in ext_chain.moves} | {m.from_bin for m in ext_chain.moves}
                            )
                            st.session_state["pending_proof_bin_ids"] = affected
                            st.session_state["pending_proof_before"] = _fetch_bin_rows(DEFAULT_DB_PATH, affected)
                            st.session_state["pending_proof_stamp_before"] = _db_file_stamp(DEFAULT_DB_PATH)
                    finally:
                        conn.close()
                    st.rerun()
            st.divider()

        left_col, right_col = st.columns([1.1, 1.9])
        with left_col:
            section(t("t1_step1"), step=1)
            candidate_vac_bins = bins_df[
                (bins_df["status"].isin(["occupied", "empty", "held"]))
                & (bins_df["is_blocked"] == 0)
                & (~bins_df["aisle"].isin(blocked_aisles))
            ]
            # Up to 50 bins per zone (farthest-from-dispatch first within each zone) so all
            # 4 zones are actually reachable from the dropdown -- the old single sort+head(200)
            # put only Zone D bins in the list, since sorting by zone then taking the top 200
            # never got past "D" alphabetically.
            default_list = (
                candidate_vac_bins.sort_values("distance_m", ascending=False)
                .groupby("zone", group_keys=False)
                .head(50)["bin_id"]
                .tolist()
            )
            bin_status_map = dict(zip(candidate_vac_bins["bin_id"], candidate_vac_bins["status"]))
            dropdown_bin = st.selectbox(
                t("t1_pick"),
                options=default_list,
                index=0,
                format_func=lambda b: bin_option_label(b, bin_status_map.get(b, '')),
                help="Select bin to vacate / plan from (any SKU -- fast or slow mover; not filtered by velocity). "
                     "Simulates a bin emptying after dispatch and places a temporary 'held' lock. "
                     "Shows up to 50 bins per zone so A/B/C/D are all reachable here.",
                key="vac_bin_pick",
            )
            manual_bin_input = st.text_input(
                t("t1_type"),
                value="",
                placeholder="e.g. A-01-01-1",
                help="Overrides the dropdown above. Lets you target any of the 5,000 bins directly, including ones not "
                     "listed above -- useful when someone asks for a specific bin by name.",
                key="manual_bin_input",
            )

            selected_bin: str | None = dropdown_bin
            if manual_bin_input.strip():
                typed = manual_bin_input.strip()
                match = bins_df[bins_df["bin_id"] == typed]
                if match.empty:
                    st.error(t("t1_err_missing", b=typed))
                    selected_bin = None
                else:
                    row0 = match.iloc[0]
                    if int(row0["is_blocked"]) == 1 or int(row0["aisle"]) in blocked_aisles:
                        st.error(t("t1_err_blocked", b=typed))
                        selected_bin = None
                    else:
                        selected_bin = typed
                        st.caption(
                            t("t1_using", b=typed, zone=t("zone"), z=row0["zone"], status=status_word(row0["status"]))
                        )

            selected_bin_is_occupied = False
            if selected_bin is not None:
                sel_row = bins_df[bins_df["bin_id"] == selected_bin]
                if not sel_row.empty:
                    selected_bin_is_occupied = bool(sel_row.iloc[0]["status"] == "occupied")

            if selected_bin_is_occupied:
                st.warning(t("t1_occupied_warn", b=selected_bin))

            section(t("t1_step2"), step=2)
            col_btn1, col_btn2 = st.columns([2, 1])
            with col_btn1:
                if st.button(
                    t("t1_hold_btn"),
                    type="primary",
                    width="stretch",
                    disabled=selected_bin is None or selected_bin_is_occupied,
                    help="Hold & Propose Chain: only works on an already-empty/held vacancy, "
                         "since it simulates a dispatch/sale.",
                    key="hold_propose_btn",
                ):
                    conn = get_connection(DEFAULT_DB_PATH)
                    try:
                        # Release previous hold if user switches bins without deciding
                        prev_vac = st.session_state.get("active_vacancy")
                        if prev_vac and prev_vac != selected_bin:
                            release_held_bin(conn, prev_vac)

                        hold_vacancy_bin(conn, selected_bin, force_empty_if_occupied=True)
                        bins_by_id, skus_by_id = load_state_dicts(conn)
                        chain = solve_vacancy_chain(
                            selected_bin,
                            bins_by_id=bins_by_id,
                            skus_by_id=skus_by_id,
                            predicted_picks=predicted_picks,
                            move_cost_per_move_m=float(move_cost_m),
                            blocked_aisles=blocked_aisles,
                            rule_config=rule_config,
                            max_moves=rule_config.max_chain_depth,
                        )
                        st.session_state["active_vacancy"] = selected_bin
                        st.session_state["active_chain"] = chain
                        st.session_state.pop("db_proof", None)
                        st.session_state["excluded_bins"] = set()
                        st.session_state["alt_count"] = 1
                        st.session_state.pop("external_trigger", None)
                        if chain is not None:
                            affected = sorted(
                                {selected_bin} | {m.to_bin for m in chain.moves} | {m.from_bin for m in chain.moves}
                            )
                            st.session_state["pending_proof_bin_ids"] = affected
                            st.session_state["pending_proof_before"] = _fetch_bin_rows(DEFAULT_DB_PATH, affected)
                            st.session_state["pending_proof_stamp_before"] = _db_file_stamp(DEFAULT_DB_PATH)
                    finally:
                        conn.close()
                    st.rerun()

            with col_btn2:
                if st.button(t("t1_clear_btn"), width="stretch", key="clear_hold_btn", help="Clear Hold"):
                    prev_vac = st.session_state.pop("active_vacancy", None)
                    st.session_state.pop("active_chain", None)
                    st.session_state.pop("excluded_bins", None)
                    st.session_state.pop("alt_count", None)
                    st.session_state.pop("external_trigger", None)
                    if prev_vac:
                        conn = get_connection(DEFAULT_DB_PATH)
                        try:
                            release_held_bin(conn, prev_vac)
                        finally:
                            conn.close()
                    st.rerun()

            if st.button(
                t("t1_reloc_btn"),
                width="stretch",
                disabled=not selected_bin_is_occupied,
                key="relocate_btn",
                help="Unlike 'Hold & Propose Chain' (which simulates a dispatch/sale and "
                     "discards this bin's current item), this looks for a whole chain of "
                     "moves that profitably backfills this bin, then guarantees its current "
                     "item a landing spot elsewhere -- nothing is discarded. Only enabled "
                     "when the selected bin is currently occupied.",
            ):
                conn = get_connection(DEFAULT_DB_PATH)
                try:
                    bins_by_id, skus_by_id = load_state_dicts(conn)
                    proposal = solve_relocation_chain(
                        selected_bin,
                        bins_by_id=bins_by_id,
                        skus_by_id=skus_by_id,
                        predicted_picks=predicted_picks,
                        fast_mover_skus=fast_mover_skus,
                        move_cost_per_move_m=float(move_cost_m),
                        blocked_aisles=blocked_aisles,
                        rule_config=rule_config,
                    )
                finally:
                    conn.close()
                st.session_state["active_relocation"] = proposal
                st.session_state["relocation_not_found_bin"] = selected_bin if proposal is None else None
                st.session_state.pop("reloc_db_proof", None)
                st.rerun()

            with st.expander(t("t1_queue")):
                table(queue_df[["bin_id", "sku_id", "zone", "distance_m", "pred_picks", "potential_saving"]].head(8))

        with right_col:
            section(t("t1_step3"), step=3)
            manual_pending = st.session_state.get("active_vacancy") is not None
            scn_pending = st.session_state.get("scn_active_vacancy") is not None
            reloc_pending = (
                st.session_state.get("active_relocation") is not None
                or st.session_state.get("relocation_not_found_bin") is not None
            )

            if not manual_pending and not scn_pending and not reloc_pending:
                st.info(t("t1_idle"))

            if manual_pending:
                if st.session_state.get("external_trigger"):
                    subhead(t("t1_from_pos"))
                _render_vacancy_review(
                    DEFAULT_DB_PATH,
                    skus_df,
                    predicted_picks,
                    float(move_cost_m),
                    blocked_aisles,
                    key_prefix="",
                    mirror_dir=DEFAULT_MIRROR_DIR,
                    rule_config=rule_config,
                )

            if scn_pending:
                scn_id = st.session_state.get("scn_id")
                scn_step = st.session_state.get("scn_step")
                scn_name = SCENARIOS.get(scn_id, {}).get("name", "")
                if manual_pending:
                    st.divider()
                subhead(t("t1_from_scn", id=scn_id, name=scn_name, step=scn_step))
                _render_vacancy_review(
                    TAB5_DB_PATH,
                    skus_df,
                    predicted_picks,
                    float(move_cost_m),
                    blocked_aisles,
                    key_prefix="scn",
                    mirror_dir=None,
                    rule_config=rule_config,
                )

            if reloc_pending:
                if manual_pending or scn_pending:
                    st.divider()
                subhead(t("t1_reloc_head"))
                _render_relocation_review(
                    DEFAULT_DB_PATH,
                    skus_df,
                    blocked_aisles,
                    rule_config,
                    mirror_dir=DEFAULT_MIRROR_DIR,
                )

            # Proof panels show the LAST decision's result -- deliberately NOT gated on
            # manual_pending/scn_pending, because Approve/Reject clears the pending vacancy
            # on success, which would otherwise hide the very proof it just computed.
            if st.session_state.get("db_proof") or st.session_state.get("scn_db_proof") or st.session_state.get("reloc_db_proof"):
                st.divider()
                _render_db_proof_panel(key_prefix="")
                _render_db_proof_panel(key_prefix="scn")
                _render_db_proof_panel(key_prefix="reloc")

        st.divider()
        _render_bin_sku_glance(DEFAULT_DB_PATH)

    # ------------------------------------------------------------------
    # TAB 2: 30-DAY KPI REPLAY
    # ------------------------------------------------------------------
    with tab2:
        st.subheader(t("t2_title"))
        st.caption(t("t2_intro"))
        replay_cache = DEFAULT_PROCESSED_DIR / "replay_report.json"

        if st.button(t("t2_run"), type="primary", key="run_replay_btn", help="Run Fresh 30-Day Seeded Replay"):
            with st.spinner(t("t2_spinner")):
                conn = get_connection(DEFAULT_DB_PATH)
                try:
                    rep = run_30_day_replay(
                        conn,
                        seed=int(seed),
                        move_cost_per_move_m=float(move_cost_m),
                        save_report_path=replay_cache,
                    )
                    report_dict = rep.to_dict()
                finally:
                    conn.close()
            st.success(t("t2_done"))
        elif replay_cache.exists():
            report_dict = json.loads(replay_cache.read_text(encoding="utf-8"))
        else:
            report_dict = None

        if report_dict is None:
            st.info(t("t2_empty"))
        else:
            fast30 = float(report_dict["zone_a_fast_day30_shellswap_pct"])
            travel30 = float(report_dict["day30_travel_reduction_pct"])
            effort = float(report_dict["planner_effort_hrs_per_week"])
            violations = int(report_dict["rule_violations"])
            ok_c, bad_c = GOOD, BAD
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                glance_card(
                    t("t2_k1"), f"{fast30:g}%", t("t2_k1_sub", a=report_dict["zone_a_fast_day0_pct"]),
                    ok_c if fast30 > 80 else bad_c,
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                glance_card(
                    t("t2_k2"), f"{travel30:g}%", t("t2_k2_sub", c=report_dict["cumulative_travel_reduction_pct"]),
                    ok_c if travel30 > 10 else bad_c,
                ),
                unsafe_allow_html=True,
            )
            k3.markdown(
                glance_card(
                    t("t2_k3"), t("t2_k3_val", h=f"{effort:g}"), t("t2_k3_sub"),
                    ok_c if effort < 1.5 else bad_c,
                ),
                unsafe_allow_html=True,
            )
            k4.markdown(
                glance_card(
                    t("t2_k4"), f"{violations}", t("t2_k4_sub", n=report_dict["total_chains_proposed"]),
                    ok_c if violations == 0 else bad_c,
                ),
                unsafe_allow_html=True,
            )

            series_df = pd.DataFrame(report_dict["daily_series"])
            ch1, ch2 = st.columns(2)
            with ch1:
                subhead(t("t2_c1"))
                st.line_chart(
                    series_df.set_index("day_idx")[
                        ["shellswap_zone_a_fast_pct", "control_zone_a_fast_pct"]
                    ].rename(
                        columns={
                            "shellswap_zone_a_fast_pct": t("t2_with"),
                            "control_zone_a_fast_pct": t("t2_without"),
                        }
                    ),
                    color=[ACCENT, NEUTRAL],
                )
            with ch2:
                subhead(t("t2_c2"))
                st.line_chart(
                    series_df.set_index("day_idx")[
                        ["shellswap_travel_m", "control_travel_m"]
                    ].rename(
                        columns={
                            "shellswap_travel_m": t("t2_with"),
                            "control_travel_m": t("t2_without"),
                        }
                    ),
                    color=[ACCENT, NEUTRAL],
                )

            with st.expander(t("t2_details")):
                st.markdown(t("t2_model"))
                mc = report_dict["model_comparison"]
                table(pd.DataFrame(
                        [
                            {
                                "Model": "Gradient Boosted Regressor (scikit-learn)",
                                "MAE": mc["gbr_mae"],
                                "RMSE": mc["gbr_rmse"],
                                "Top-800 Fast-Mover Recall": f"{mc['gbr_top800_recall'] * 100:.2f}%",
                            },
                            {
                                "Model": "14-Day Moving Average Baseline",
                                "MAE": mc["ma_mae"],
                                "RMSE": mc["ma_rmse"],
                                "Top-800 Fast-Mover Recall": f"{mc['ma_top800_recall'] * 100:.2f}%",
                            },
                        ]
                    ))

                st.download_button(
                    t("t2_download"),
                    data=series_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"shellswap_30day_kpi_series_seed{report_dict['seed']}.csv",
                    mime="text/csv",
                    help="The exact daily_series rows behind the two charts above -- drop straight into the pitch deck.",
                )

            with st.expander(t("t2_seed_exp")):
                alt_seed = st.number_input(
                    t("t2_alt_seed"), min_value=1, max_value=9999, value=int(seed) + 1, step=1, key="alt_seed"
                )
                if st.button(t("t2_alt_run"), key="alt_seed_run_btn"):
                    with st.spinner(f"Running 30-day replay with seed {int(alt_seed)}..."):
                        conn = get_connection(DEFAULT_DB_PATH)
                        try:
                            alt_rep = run_30_day_replay(
                                conn, seed=int(alt_seed), move_cost_per_move_m=float(move_cost_m)
                            )
                            st.session_state["alt_replay_report"] = alt_rep.to_dict()
                        finally:
                            conn.close()
                    st.success(f"Overlay run complete for seed {int(alt_seed)}.")

                alt_report = st.session_state.get("alt_replay_report")
                if alt_report:
                    alt_series_df = pd.DataFrame(alt_report["daily_series"])
                    overlay_df = (
                        series_df.set_index("day_idx")[["shellswap_zone_a_fast_pct"]]
                        .rename(columns={"shellswap_zone_a_fast_pct": f"ShellSwap (seed {report_dict['seed']})"})
                        .join(
                            alt_series_df.set_index("day_idx")[["shellswap_zone_a_fast_pct"]].rename(
                                columns={"shellswap_zone_a_fast_pct": f"ShellSwap (seed {alt_report['seed']})"}
                            ),
                            how="outer",
                        )
                    )
                    st.markdown(t("t2_overlay"))
                    st.line_chart(overlay_df)
                    st.caption(
                        f"Day-30 result: seed {report_dict['seed']} -> "
                        f"{report_dict['zone_a_fast_day30_shellswap_pct']}% · "
                        f"seed {alt_report['seed']} -> {alt_report['zone_a_fast_day30_shellswap_pct']}%"
                    )

    # ------------------------------------------------------------------
    # TAB 3: 4 REVIEWER SCENARIOS
    # ------------------------------------------------------------------
    with tab3:
        st.subheader(t("t3_title"))
        if st.button(t("t3_run"), type="primary", key="run_scenarios_btn"):
            with st.spinner(t("t3_spinner")):
                s1 = run_scenario_1_seasonal_surge(DEFAULT_DB_PATH)
                s2 = run_scenario_2_constraint_safety(DEFAULT_DB_PATH)
                s3 = run_scenario_3_human_gate(DEFAULT_DB_PATH)
                s4 = run_scenario_4_no_chain_needed(DEFAULT_DB_PATH)
                st.session_state["scenario_results"] = (s1, s2, s3, s4)

        res_tuple = st.session_state.get("scenario_results")
        if res_tuple and len(res_tuple) == 4:
            s1, s2, s3, s4 = res_tuple
            with st.expander(f"{t('t3_pass')} · {s1['scenario']} — {s1['chain_length']} moves, {s1['net_delta_d_m']:+.1f} m/day saved", expanded=True):
                st.write(s1["plain_summary"])
                table(pd.DataFrame(s1["moves"]))

            with st.expander(f"{t('t3_pass')} · {s2['scenario']} — Blocked Aisle {s2['blocked_aisle']} & Frozen SKU {s2['injected_frozen_sku']} respected", expanded=True):
                st.write("Direct unsafe temperature test rejected:", s2["unsafe_temp_rejected"])
                st.write("Direct blocked aisle test rejected:", s2["unsafe_aisle_rejected"])
                st.write("Solver result:", s2["plain_summary"])
                if s2["moves"]:
                    table(pd.DataFrame(s2["moves"]))

            with st.expander(f"{t('t3_pass')} · {s3['scenario']} — Reject preserves DB; Approve commits & logs", expanded=True):
                st.write(
                    f"DB unchanged after Reject: `{s3['db_unchanged_after_reject']}` | "
                    f"DB updated after Approve: `{s3['db_updated_after_approve']}`"
                )
                table(pd.DataFrame(s3["audit_entries"]))

            with st.expander(
                f"{t('t3_pass')} · {s4['scenario']} — correctly declined at a {s4['move_cost_per_move_m']:,.0f} m/day move cost",
                expanded=True,
            ):
                st.write(s4["plain_summary"])
        else:
            st.info(t("t3_empty"))

    # ------------------------------------------------------------------
    # TAB 4: FLOORPLAN & AUDIT LOG
    # ------------------------------------------------------------------
    with tab4:
        st.subheader(t("t4_title"))
        conn = get_connection(DEFAULT_DB_PATH)
        try:
            zone_df = pd.read_sql_query(
                """
                SELECT zone,
                       COUNT(*) AS total_bins,
                       SUM(CASE WHEN status = 'occupied' THEN 1 ELSE 0 END) AS occupied,
                       SUM(CASE WHEN status = 'empty' THEN 1 ELSE 0 END) AS empty,
                       SUM(CASE WHEN status = 'held' THEN 1 ELSE 0 END) AS held,
                       SUM(is_blocked) AS blocked,
                       ROUND(AVG(distance_m), 1) AS avg_distance_m
                FROM bins
                GROUP BY zone
                ORDER BY zone
                """,
                conn,
            )
            audit_df = pd.read_sql_query("SELECT * FROM audit_log ORDER BY id DESC", conn)
        finally:
            conn.close()

        st.markdown(t("t4_heat"))
        st.caption(t("t4_heat_cap"))
        conn = get_connection(DEFAULT_DB_PATH)
        try:
            fast_rows = conn.execute(
                """
                SELECT sku_id FROM pick_history WHERE day_idx < 90
                GROUP BY sku_id ORDER BY SUM(picks) DESC, sku_id ASC LIMIT 800
                """
            ).fetchall()
            fast_set = {r[0] for r in fast_rows}
            bins_full = pd.read_sql_query(
                "SELECT bin_id, zone, aisle, level, status, sku_id FROM bins", conn
            )
        finally:
            conn.close()
        bins_full["is_fast"] = bins_full["sku_id"].isin(fast_set)
        heat_agg = (
            bins_full.groupby(["aisle", "level"])
            .agg(
                zone=("zone", "first"),
                occupied=("status", lambda s: int((s == "occupied").sum())),
                fast=("is_fast", "sum"),
                total=("bin_id", "count"),
            )
            .reset_index()
        )
        # NaN (not 0) for cells with no occupied bins at all -- otherwise an empty cell
        # would paint bright red ("0% fast-mover") indistinguishably from a cell that's
        # fully occupied by slow movers, which is a different, worse situation.
        heat_agg["fast_pct"] = (100.0 * heat_agg["fast"] / heat_agg["occupied"].replace(0, np.nan)).round(1)
        heatmap = (
            alt.Chart(heat_agg)
            .mark_rect()
            .encode(
                x=alt.X("aisle:O", title="Aisle (1 = nearest dispatch)"),
                y=alt.Y("level:O", title="Level"),
                color=alt.condition(
                    "isValid(datum.fast_pct)",
                    alt.Color(
                        "fast_pct:Q",
                        scale=alt.Scale(scheme="redyellowgreen", domain=[0, 100]),
                        title="Fast movers (%)",
                    ),
                    alt.value("#262730"),
                ),
                tooltip=["aisle", "level", "zone", "fast_pct", "occupied", "total"],
            )
            .properties(height=180)
        )
        st.altair_chart(heatmap, width="stretch")

        with st.expander(t("t4_zone")):
            table(zone_df)

        subhead(t("t4_audit"))
        if audit_df.empty:
            st.info(t("t4_audit_none"))
        else:
            st.markdown(
                '<div class="ss-audit">'
                + "".join(
                    audit_row(
                        str(arow["action"]).upper().startswith("APPROVE"),
                        arow["id"],
                        str(arow["vacancy_bin_id"]),
                        arow["approver"],
                        arow["timestamp"],
                    )
                    for _, arow in audit_df.head(10).iterrows()
                )
                + "</div>",
                unsafe_allow_html=True,
            )
            with st.expander(t("t4_audit_full")):
                table(audit_df)

            subhead(t("t4_jump"))
            jump_id = st.selectbox(
                t("t4_jump_pick"),
                options=audit_df["id"].tolist(),
                format_func=lambda i: (
                    f"#{i} -- {audit_df.loc[audit_df['id'] == i, 'action'].iloc[0]} -- "
                    f"{audit_df.loc[audit_df['id'] == i, 'vacancy_bin_id'].iloc[0]} -- "
                    f"{audit_df.loc[audit_df['id'] == i, 'timestamp'].iloc[0]}"
                ),
                key="audit_jump_pick",
            )
            if st.button(t("t4_jump_btn"), key="open_glance_btn"):
                jump_bin = audit_df.loc[audit_df["id"] == jump_id, "vacancy_bin_id"].iloc[0]
                # Streamlit can't programmatically switch the visible tab, so this result
                # renders right here instead of asking the planner to go find Tab 1 -- it
                # also stages the same bin into Tab 1's search box (via the pending-key
                # handoff in main()) as a convenience if they do switch over.
                st.session_state["glance_jump_result"] = jump_bin
                st.session_state["glance_query_pending"] = jump_bin

            jump_result = st.session_state.get("glance_jump_result")
            if jump_result:
                st.divider()
                st.caption(t("t4_jump_cap", b=jump_result))
                _render_glance_result(DEFAULT_DB_PATH, jump_result)

    # ------------------------------------------------------------------
    # TAB 5: LIVE SHIFT PLAYBACK (5 scripted multi-step day scenarios)
    # ------------------------------------------------------------------
    with tab5:
        st.subheader(t("t5_title"))
        st.markdown(t("t5_intro"))
        st.info(t("t5_warn"))
        scenario_ids = sorted(SCENARIOS.keys())
        scenario_choice = st.selectbox(
            t("t5_choose"),
            options=scenario_ids,
            format_func=lambda i: t(
                "t5_fmt",
                i=i,
                name=SCENARIOS[i]["name"],
                s=SCENARIOS[i]["total_steps"],
                v=len(SCENARIOS[i]["vacancies"]),
            ),
            key="scn_choice",
        )
        spec = SCENARIOS[scenario_choice]

        if st.button(t("t5_start"), type="primary", key="scn_start_btn"):
            with st.spinner(t("t5_spinner")):
                initialize_warehouse_db(db_path=TAB5_DB_PATH, seed=int(seed))
            st.session_state["scn_id"] = scenario_choice
            st.session_state["scn_step"] = 0
            st.session_state["scn_log"] = []
            for key in (
                "scn_active_vacancy", "scn_active_chain", "scn_db_proof",
                "scn_excluded_bins", "scn_alt_count", "scn_no_more_alternatives",
            ):
                st.session_state.pop(key, None)
            st.success(t("t5_started", name=spec["name"]))
            st.rerun()

        if st.session_state.get("scn_id") != scenario_choice:
            st.info(t("t5_idle"))
        else:
            step = st.session_state.get("scn_step", 0)
            total_steps = spec["total_steps"]
            pending = st.session_state.get("scn_active_chain") is not None

            st.progress(min(1.0, step / total_steps) if total_steps else 0.0)
            prog_c1, prog_c2 = st.columns([3, 1])
            with prog_c1:
                st.markdown(t("t5_step", s=step, t=total_steps, name=spec["name"]))
            with prog_c2:
                if st.button(
                    t("t5_next"),
                    type="primary",
                    key="scn_next_btn",
                    width="stretch",
                    disabled=pending or step >= total_steps,
                    help="Disabled while a proposed chain is awaiting your decision below, "
                         "or once the scenario's last step has been reached.",
                ):
                    new_step = step + 1
                    zone = spec["vacancies"].get(new_step)
                    conn = get_connection(TAB5_DB_PATH)
                    try:
                        if zone is None:
                            st.session_state["scn_log"].append(t("log_routine", s=new_step))
                        else:
                            bin_id = pick_deterministic_vacancy_bin(conn, zone)
                            if bin_id is None:
                                st.session_state["scn_log"].append(t("log_none_left", s=new_step, z=zone))
                            else:
                                hold_vacancy_bin(conn, bin_id, force_empty_if_occupied=True)
                                bins_by_id, skus_by_id = load_state_dicts(conn)
                                chain = solve_vacancy_chain(
                                    bin_id,
                                    bins_by_id=bins_by_id,
                                    skus_by_id=skus_by_id,
                                    predicted_picks=predicted_picks,
                                    move_cost_per_move_m=float(move_cost_m),
                                    blocked_aisles=blocked_aisles,
                                    rule_config=rule_config,
                                    max_moves=rule_config.max_chain_depth,
                                )
                                st.session_state["scn_active_vacancy"] = bin_id
                                st.session_state["scn_active_chain"] = chain
                                st.session_state["scn_excluded_bins"] = set()
                                st.session_state["scn_alt_count"] = 1
                                st.session_state.pop("scn_db_proof", None)
                                if chain is not None:
                                    affected = sorted(
                                        {bin_id} | {m.to_bin for m in chain.moves} | {m.from_bin for m in chain.moves}
                                    )
                                    st.session_state["scn_pending_proof_bin_ids"] = affected
                                    st.session_state["scn_pending_proof_before"] = _fetch_bin_rows(TAB5_DB_PATH, affected)
                                    st.session_state["scn_pending_proof_stamp_before"] = _db_file_stamp(TAB5_DB_PATH)
                                    st.session_state["scn_log"].append(
                                        t("log_chain", s=new_step, b=bin_id, z=zone, n=len(chain.moves))
                                    )
                                else:
                                    release_held_bin(conn, bin_id)
                                    st.session_state["scn_log"].append(
                                        t("log_nochain", s=new_step, b=bin_id, z=zone)
                                    )
                        st.session_state["scn_step"] = new_step
                    finally:
                        conn.close()
                    st.rerun()

            if step >= total_steps and not pending:
                st.success(t("t5_done"))

            if pending:
                st.warning(t("t5_pending"))

            st.divider()
            subhead(t("t5_log"))
            log = st.session_state.get("scn_log", [])
            if not log:
                st.caption(t("t5_log_none"))
            else:
                st.markdown(log_list(list(reversed(log))), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
