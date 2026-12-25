use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use rusqlite::Connection;

use crate::charts::{self, LogState, MetricRow};

mod views;
pub use views::render_hpo;

// ── Trial Types ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialState {
    Running,
    Complete,
    Pruned,
    Fail,
    Waiting,
}

impl TrialState {
    fn from_optuna(s: &str) -> Self {
        match s {
            "COMPLETE" => Self::Complete,
            "RUNNING" => Self::Running,
            "PRUNED" => Self::Pruned,
            "FAIL" => Self::Fail,
            "WAITING" => Self::Waiting,
            _ => Self::Fail,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Running => "RUNNING",
            Self::Complete => "COMPLETE",
            Self::Pruned => "PRUNED",
            Self::Fail => "FAIL",
            Self::Waiting => "WAITING",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrialInfo {
    pub number: i64,
    pub state: TrialState,
    pub value: Option<f64>,
    pub params: Vec<Option<f64>>,
    pub categorical_labels: Vec<Option<String>>,
    pub duration_secs: Option<f64>,
    pub group_name: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamType {
    Float,
    Int,
    Categorical,
}

#[derive(Debug)]
#[allow(dead_code)]
pub struct HpoData {
    pub study_id: i64,
    pub study_name: String,
    pub maximize: bool,
    pub trials: Vec<TrialInfo>,
    pub param_names: Vec<String>,
    pub param_types: Vec<ParamType>,
    pub best_trial_idx: Option<usize>,
    pub total_trials_expected: Option<usize>,
}

impl HpoData {
    fn empty(study_id: i64, study_name: String, maximize: bool) -> Self {
        Self {
            study_id,
            study_name,
            maximize,
            trials: Vec::new(),
            param_names: Vec::new(),
            param_types: Vec::new(),
            best_trial_idx: None,
            total_trials_expected: None,
        }
    }
}

// ── App State ─────────────────────────────────────────────────────────────

pub struct HpoApp {
    // Data
    pub db_path: PathBuf,
    pub conn: Connection,
    pub hpo_data: HpoData,
    pub best_trial_metrics: Vec<MetricRow>,
    pub best_trial_log: LogState,
    pub detail_metrics: Vec<MetricRow>,
    pub detail_log: LogState,

    // UI state
    pub active_tab: usize,
    pub log_y: bool,
    pub log_x: bool,
    pub selected_trial: usize,
    pub trial_detail_mode: bool,
    /// User-specified Y-axis bounds for objective value charts (None = auto)
    pub y_bounds: Option<(f64, f64)>,

    // Timing
    pub interval: Duration,
    last_db_poll: Instant,
    data_version: Option<i64>,
    last_best_csv_modified: Option<SystemTime>,
    last_detail_csv_modified: Option<SystemTime>,
}

fn resolve_bounds(bounds: Option<(f64, f64)>, min: f64, max: f64) -> (f64, f64) {
    let (lo, hi) = bounds.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let span = (max - min).max(1e-10);
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => (lo, hi),
        (true, false) => (
            lo,
            if max > lo {
                max
            } else {
                lo + span.max(lo.abs() * 0.1)
            },
        ),
        (false, true) => (
            if min < hi {
                min
            } else {
                hi - span.max(hi.abs() * 0.1)
            },
            hi,
        ),
        (false, false) => (min, max.max(min + 1e-10)),
    }
}

impl HpoApp {
    pub fn total_tabs(&self) -> usize {
        4 // Overview, Parameters, Best Trial, Trials
    }

    pub fn tab_names(&self) -> Vec<&'static str> {
        vec!["Overview", "Parameters", "Best Trial", "Trials"]
    }

    fn poll_db(&mut self) {
        if self.last_db_poll.elapsed() < self.interval {
            return;
        }
        self.last_db_poll = Instant::now();

        // Observe commits on the training connection, including state-only updates.
        let Ok(version) = self
            .conn
            .query_row("PRAGMA data_version", [], |row| row.get::<_, i64>(0))
        else {
            return;
        };
        if self.data_version == Some(version) {
            return;
        }
        self.data_version = Some(version);

        self.reload_trials();
        self.reload_best_trial_csv();
    }

    fn reload_trials(&mut self) {
        self.load_param_names();

        // Load trials
        let mut stmt = match self.conn.prepare(
            "SELECT t.trial_id, t.number,
                    CASE t.state
                        WHEN 'COMPLETE' THEN 'COMPLETE'
                        WHEN 'RUNNING' THEN 'RUNNING'
                        WHEN 'PRUNED' THEN 'PRUNED'
                        WHEN 'FAIL' THEN 'FAIL'
                        WHEN 'WAITING' THEN 'WAITING'
                        ELSE t.state
                    END as state_str,
                    tv.value,
                    ROUND((julianday(t.datetime_complete) - julianday(t.datetime_start)) * 86400, 3)
             FROM trials t
             LEFT JOIN trial_values tv ON t.trial_id = tv.trial_id AND tv.objective = 0
             WHERE t.study_id = ?1
             ORDER BY t.number",
        ) {
            Ok(s) => s,
            Err(_) => return,
        };

        let trial_rows: Vec<(i64, i64, String, Option<f64>, Option<f64>)> =
            match stmt.query_map([self.hpo_data.study_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, Option<f64>>(3)?,
                    row.get::<_, Option<f64>>(4)?,
                ))
            }) {
                Ok(rows) => rows.filter_map(|r| r.ok()).collect(),
                Err(_) => return,
            };

        let mut trials = Vec::new();
        for (trial_id, number, state_str, value, duration_secs) in &trial_rows {
            // Load params for this trial
            let params = self.load_trial_params(*trial_id);
            let categorical_labels = self.load_trial_categorical_labels(*trial_id);

            // Load group_name
            let group_name: Option<String> = self
                .conn
                .query_row(
                    "SELECT json_extract(value_json,'$') FROM trial_user_attributes WHERE trial_id = ?1 AND key = 'group_name'",
                    [trial_id],
                    |row| row.get::<_, String>(0),
                )
                .ok();

            trials.push(TrialInfo {
                number: *number,
                state: TrialState::from_optuna(state_str),
                value: *value,
                params,
                categorical_labels,
                duration_secs: duration_secs.filter(|s| *s >= 0.0),
                group_name,
            });
        }

        // Find best trial
        let best_idx = trials
            .iter()
            .enumerate()
            .filter(|(_, t)| t.state == TrialState::Complete && t.value.is_some())
            .min_by(|(_, a), (_, b)| self.compare(a.value.unwrap(), b.value.unwrap()))
            .map(|(i, _)| i);

        if best_idx != self.hpo_data.best_trial_idx {
            self.best_trial_metrics.clear();
            self.last_best_csv_modified = None;
        }
        // Keep a selected detail view attached to the same trial when ranks move.
        let selection = self
            .trial_detail_mode
            .then(|| {
                self.sorted_trial_indices()
                    .get(self.selected_trial)
                    .map(|&i| self.hpo_data.trials[i].number)
            })
            .flatten();
        self.hpo_data.trials = trials;
        self.hpo_data.best_trial_idx = best_idx;
        if let Some(number) = selection {
            if let Some(pos) = self
                .sorted_trial_indices()
                .iter()
                .position(|&i| self.hpo_data.trials[i].number == number)
            {
                self.selected_trial = pos;
            }
        }

        // Clamp selected_trial
        if !self.hpo_data.trials.is_empty() && self.selected_trial >= self.hpo_data.trials.len() {
            self.selected_trial = self.hpo_data.trials.len() - 1;
        }
    }

    fn load_param_names(&mut self) {
        let mut stmt = match self.conn.prepare(
            "SELECT DISTINCT tp.param_name, tp.distribution_json
             FROM trial_params tp
             JOIN trials t ON tp.trial_id = t.trial_id
             WHERE t.study_id = ?1
             ORDER BY tp.param_name",
        ) {
            Ok(s) => s,
            Err(_) => return,
        };

        let rows: Vec<(String, String)> = match stmt.query_map([self.hpo_data.study_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        }) {
            Ok(r) => r.filter_map(|r| r.ok()).collect(),
            Err(_) => return,
        };

        self.hpo_data.param_names.clear();
        self.hpo_data.param_types.clear();
        for (name, dist_json) in rows {
            let ptype = if dist_json.contains("Categorical") {
                ParamType::Categorical
            } else if dist_json.contains("Int") {
                ParamType::Int
            } else {
                ParamType::Float
            };
            if !self.hpo_data.param_names.contains(&name) {
                self.hpo_data.param_names.push(name);
                self.hpo_data.param_types.push(ptype);
            }
        }
    }

    fn load_trial_params(&self, trial_id: i64) -> Vec<Option<f64>> {
        self.hpo_data
            .param_names
            .iter()
            .map(|name| {
                self.conn
                    .query_row(
                        "SELECT param_value FROM trial_params WHERE trial_id = ?1 AND param_name = ?2",
                        rusqlite::params![trial_id, name],
                        |row| row.get::<_, f64>(0),
                    )
                    .ok()
            })
            .collect()
    }

    fn load_trial_categorical_labels(&self, trial_id: i64) -> Vec<Option<String>> {
        self.hpo_data
            .param_names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                if self.hpo_data.param_types.get(i) == Some(&ParamType::Categorical) {
                    self.conn
                        .query_row(
                            "SELECT CAST(json_extract(distribution_json, '$.attributes.choices[' || CAST(param_value AS INTEGER) || ']') AS TEXT)
                             FROM trial_params WHERE trial_id = ?1 AND param_name = ?2",
                            rusqlite::params![trial_id, name],
                            |row| row.get::<_, String>(0),
                        )
                        .ok()
                } else {
                    None
                }
            })
            .collect()
    }

    fn reload_best_trial_csv(&mut self) {
        let Some(best_idx) = self.hpo_data.best_trial_idx else {
            return;
        };
        let Some(group_name) = self.hpo_data.trials[best_idx].group_name.clone() else {
            return;
        };
        load_trial_csv(
            &self.db_path,
            &group_name,
            self.log_y,
            &mut self.best_trial_metrics,
            &mut self.best_trial_log,
            &mut self.last_best_csv_modified,
        );
    }

    pub fn reload_detail_trial_csv(&mut self) {
        if !self.trial_detail_mode {
            return;
        }
        let sorted = self.sorted_trial_indices();
        if self.selected_trial >= sorted.len() {
            return;
        }
        let group_name = match &self.hpo_data.trials[sorted[self.selected_trial]].group_name {
            Some(g) => g.clone(),
            None => return,
        };
        load_trial_csv(
            &self.db_path,
            &group_name,
            self.log_y,
            &mut self.detail_metrics,
            &mut self.detail_log,
            &mut self.last_detail_csv_modified,
        );
    }

    fn compare(&self, a: f64, b: f64) -> std::cmp::Ordering {
        if self.hpo_data.maximize {
            b.total_cmp(&a)
        } else {
            a.total_cmp(&b)
        }
    }

    /// Rank completed objectives only. Show unfinished trials afterwards by number.
    pub fn sorted_trial_indices(&self) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..self.hpo_data.trials.len()).collect();
        indices.sort_by(|&a, &b| {
            let ta = &self.hpo_data.trials[a];
            let tb = &self.hpo_data.trials[b];
            let objective = |t: &TrialInfo| t.value.filter(|_| t.state == TrialState::Complete);
            match (objective(ta), objective(tb)) {
                (Some(va), Some(vb)) => self.compare(va, vb),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => ta.number.cmp(&tb.number),
            }
        });
        indices
    }

    /// Compute best-so-far convergence curve: (trial_number, best_value_so_far)
    pub fn convergence_curve(&self) -> Vec<(f64, f64)> {
        let mut best_so_far = if self.hpo_data.maximize {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let mut curve = Vec::new();
        for trial in &self.hpo_data.trials {
            if trial.state == TrialState::Complete {
                if let Some(v) = trial.value {
                    if self.compare(v, best_so_far).is_lt() {
                        best_so_far = v;
                    }
                    curve.push((trial.number as f64, best_so_far));
                }
            }
        }
        curve
    }

    /// Compute Y-axis bounds from trial objective values (original scale, not log).
    fn interactive_bounds(&self) -> (f64, f64) {
        if let Some((lo, hi)) = self.y_bounds {
            if lo.is_finite() && hi.is_finite() {
                return (lo, hi);
            }
        }
        let values: Vec<f64> = self
            .hpo_data
            .trials
            .iter()
            .filter_map(|t| t.value)
            .collect();
        let (min, max) = if values.is_empty() {
            (0., 1.)
        } else {
            (
                values.iter().copied().fold(f64::INFINITY, f64::min),
                values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            )
        };
        resolve_bounds(self.y_bounds, min, max)
    }

    pub fn handle_event(&mut self, ev: Event) -> bool {
        if let Event::Key(key) = ev {
            if key.kind != KeyEventKind::Press {
                return false;
            }
            match key.code {
                KeyCode::Char('q') => return true,
                KeyCode::Char('l') => {
                    self.log_y = !self.log_y;
                    self.best_trial_log.log_scale = self.log_y;
                    self.detail_log.log_scale = self.log_y;
                }
                KeyCode::Char('x') => {
                    if self.active_tab == 1 {
                        self.log_x = !self.log_x;
                    }
                }
                KeyCode::Esc => {
                    if self.trial_detail_mode {
                        self.trial_detail_mode = false;
                    } else {
                        return true;
                    }
                }
                KeyCode::Tab | KeyCode::Right => {
                    if !self.trial_detail_mode {
                        let n = self.total_tabs();
                        self.active_tab = (self.active_tab + 1) % n;
                    }
                }
                KeyCode::BackTab | KeyCode::Left => {
                    if !self.trial_detail_mode {
                        let n = self.total_tabs();
                        self.active_tab = (self.active_tab + n - 1) % n;
                    }
                }
                KeyCode::Up => {
                    if self.active_tab == 3 && !self.trial_detail_mode {
                        // Trials table: row selection
                        if self.selected_trial > 0 {
                            self.selected_trial -= 1;
                        }
                    } else {
                        // Other tabs: pan Y axis up
                        let (lo, hi) = self.interactive_bounds();
                        let shift = (hi - lo) * 0.1;
                        self.y_bounds = Some((lo + shift, hi + shift));
                    }
                }
                KeyCode::Down => {
                    if self.active_tab == 3 && !self.trial_detail_mode {
                        // Trials table: row selection
                        let max = self.sorted_trial_indices().len().saturating_sub(1);
                        if self.selected_trial < max {
                            self.selected_trial += 1;
                        }
                    } else {
                        // Other tabs: pan Y axis down
                        let (lo, hi) = self.interactive_bounds();
                        let shift = (hi - lo) * 0.1;
                        self.y_bounds = Some((lo - shift, hi - shift));
                    }
                }
                KeyCode::Char('+') | KeyCode::Char('=') => {
                    // Zoom in: narrow Y range by 20%
                    let (lo, hi) = self.interactive_bounds();
                    let center = (lo + hi) / 2.0;
                    let half = (hi - lo) / 2.0 * 0.8;
                    self.y_bounds = Some((center - half, center + half));
                }
                KeyCode::Char('-') => {
                    // Zoom out: widen Y range by 25%
                    let (lo, hi) = self.interactive_bounds();
                    let center = (lo + hi) / 2.0;
                    let half = (hi - lo) / 2.0 * 1.25;
                    self.y_bounds = Some((center - half, center + half));
                }
                KeyCode::Char('r') => {
                    // Reset to auto range
                    self.y_bounds = None;
                }
                KeyCode::Enter => {
                    if self.active_tab == 3
                        && !self.trial_detail_mode
                        && !self.hpo_data.trials.is_empty()
                    {
                        self.detail_metrics.clear();
                        self.trial_detail_mode = true;
                        self.last_detail_csv_modified = None;
                        self.reload_detail_trial_csv();
                    }
                }
                _ => {}
            }
        }
        false
    }
}

/// Free function to avoid borrow-checker conflicts (db_path + metrics are both fields of HpoApp).
fn load_trial_csv(
    db_path: &Path,
    group_name: &str,
    log_y: bool,
    metrics: &mut Vec<MetricRow>,
    log_state: &mut LogState,
    last_modified: &mut Option<SystemTime>,
) {
    // Never interpret database values as globs, absolute paths or parent traversals.
    let group = Path::new(group_name);
    if !group
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        return;
    }
    let root = db_path.parent().unwrap_or(Path::new("."));
    let csv_path = root.join(group).join("metrics.csv");
    let (Ok(parent), Ok(file)) = (root.canonicalize(), csv_path.canonicalize()) else {
        return;
    };
    if !file.starts_with(parent) {
        return;
    }

    // Check modification time
    if let Ok(meta) = fs::metadata(&csv_path) {
        if let Ok(modified) = meta.modified() {
            if *last_modified == Some(modified) {
                return;
            }
            *last_modified = Some(modified);
        }
    }

    let (rows, _extras) = charts::load_metrics_csv(&csv_path);
    *log_state = LogState::from_metrics(&rows);
    log_state.log_scale = log_y;
    *metrics = rows;
}

// ── Public entry point ────────────────────────────────────────────────────

pub fn run_hpo(
    db_path: PathBuf,
    study_name: Option<String>,
    interval: Duration,
    y_bounds: Option<(f64, f64)>,
) -> Result<()> {
    let db_path = db_path.canonicalize()?;
    let conn = Connection::open_with_flags(&db_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;

    // Resolve study
    let (study_id, resolved_name) = if let Some(name) = study_name {
        let id: i64 = conn.query_row(
            "SELECT study_id FROM studies WHERE study_name = ?1",
            [&name],
            |row| row.get(0),
        )?;
        (id, name)
    } else {
        // Auto-detect: require exactly one study
        let mut stmt = conn.prepare("SELECT study_id, study_name FROM studies")?;
        let studies: Vec<(i64, String)> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .filter_map(|r| r.ok())
            .collect();
        match studies.len() {
            0 => anyhow::bail!("No studies found in database"),
            1 => studies.into_iter().next().unwrap(),
            n => {
                let names: Vec<&str> = studies.iter().map(|(_, n)| n.as_str()).collect();
                anyhow::bail!(
                    "Multiple studies found ({}). Use --study to specify: {:?}",
                    n,
                    names
                );
            }
        }
    };

    let direction: String = conn.query_row(
        "SELECT direction FROM study_directions WHERE study_id=?1 AND objective=0",
        [study_id],
        |row| row.get(0),
    )?;
    let hpo_data = HpoData::empty(study_id, resolved_name, direction == "MAXIMIZE");

    let mut app = HpoApp {
        db_path,
        conn,
        hpo_data,
        best_trial_metrics: Vec::new(),
        best_trial_log: LogState {
            log_scale: false,
            has_nonpositive: false,
            symlog_c: 1.0,
        },
        detail_metrics: Vec::new(),
        detail_log: LogState {
            log_scale: false,
            has_nonpositive: false,
            symlog_c: 1.0,
        },
        active_tab: 0,
        log_y: false,
        log_x: false,
        selected_trial: 0,
        trial_detail_mode: false,
        y_bounds,
        interval,
        last_db_poll: Instant::now() - interval, // Force immediate poll
        data_version: None,
        last_best_csv_modified: None,
        last_detail_csv_modified: None,
    };

    let mut terminal = ratatui::init();
    let result = run_hpo_app(&mut terminal, &mut app);
    ratatui::restore();
    result
}

fn run_hpo_app(terminal: &mut ratatui::DefaultTerminal, app: &mut HpoApp) -> Result<()> {
    loop {
        app.poll_db();
        if app.trial_detail_mode {
            app.reload_detail_trial_csv();
        }
        terminal.draw(|f| render_hpo(f, app))?;
        if event::poll(app.interval)? && app.handle_event(event::read()?) {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trial_state_from_optuna() {
        assert_eq!(TrialState::from_optuna("COMPLETE"), TrialState::Complete);
        assert_eq!(TrialState::from_optuna("PRUNED"), TrialState::Pruned);
        assert_eq!(TrialState::from_optuna("RUNNING"), TrialState::Running);
        assert_eq!(TrialState::from_optuna("FAIL"), TrialState::Fail);
        assert_eq!(TrialState::from_optuna("UNKNOWN"), TrialState::Fail);
    }

    #[test]
    fn sorted_indices_best_first() {
        let data = HpoData {
            study_id: 1,
            study_name: "test".into(),
            maximize: false,
            trials: vec![
                TrialInfo {
                    number: 0,
                    state: TrialState::Complete,
                    value: Some(0.5),
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
                TrialInfo {
                    number: 1,
                    state: TrialState::Complete,
                    value: Some(0.1),
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
                TrialInfo {
                    number: 2,
                    state: TrialState::Running,
                    value: None,
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
                TrialInfo {
                    number: 3,
                    state: TrialState::Complete,
                    value: Some(0.3),
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
            ],
            param_names: vec![],
            param_types: vec![],
            best_trial_idx: Some(1),
            total_trials_expected: None,
        };

        let app = HpoApp {
            db_path: PathBuf::new(),
            conn: Connection::open_in_memory().unwrap(),
            hpo_data: data,
            best_trial_metrics: vec![],
            best_trial_log: LogState {
                log_scale: false,
                has_nonpositive: false,
                symlog_c: 1.0,
            },
            detail_metrics: vec![],
            detail_log: LogState {
                log_scale: false,
                has_nonpositive: false,
                symlog_c: 1.0,
            },
            active_tab: 0,
            log_y: false,
            log_x: false,
            selected_trial: 0,
            trial_detail_mode: false,
            y_bounds: None,
            interval: Duration::from_secs(1),
            last_db_poll: Instant::now(),
            data_version: None,
            last_best_csv_modified: None,
            last_detail_csv_modified: None,
        };

        let sorted = app.sorted_trial_indices();
        // Best first: trial 1 (0.1), trial 3 (0.3), trial 0 (0.5), trial 2 (None → bottom)
        assert_eq!(sorted, vec![1, 3, 0, 2]);

        let mut app = app;
        for limits in [(0.8, f64::INFINITY), (f64::NEG_INFINITY, -1.)] {
            for key in [
                KeyCode::Char('+'),
                KeyCode::Char('-'),
                KeyCode::Up,
                KeyCode::Down,
            ] {
                app.y_bounds = Some(limits);
                app.handle_event(Event::Key(event::KeyEvent::new(
                    key,
                    event::KeyModifiers::NONE,
                )));
                let (lo, hi) = app.y_bounds.unwrap();
                assert!(lo.is_finite() && hi.is_finite() && lo < hi);
            }
        }
        app.y_bounds = None;
        app.hpo_data.trials[1].state = TrialState::Pruned;
        assert_eq!(app.sorted_trial_indices(), vec![3, 0, 1, 2]);
        app.hpo_data.maximize = true;
        assert_eq!(app.sorted_trial_indices(), vec![0, 3, 1, 2]);

        app.conn.execute_batch("
            CREATE TABLE trials(trial_id, number, study_id, state, datetime_start, datetime_complete);
            CREATE TABLE trial_values(trial_id,objective,value);
            CREATE TABLE trial_params(trial_id,param_name,distribution_json,param_value);
            CREATE TABLE trial_user_attributes(trial_id,key,value_json);
            INSERT INTO trials VALUES(1,0,1,'COMPLETE','2024-01-31 23:00:00','2024-02-01 01:00:00'),
              (2,1,1,'COMPLETE','2024-02-28 12:00:00','2024-03-01 12:00:00'),
              (3,2,1,'RUNNING','2024-12-31 23:59:59',NULL);
        ").unwrap();
        app.reload_trials();
        assert_eq!(app.hpo_data.trials[0].duration_secs, Some(7200.0));
        assert_eq!(app.hpo_data.trials[1].duration_secs, Some(172800.0));
        assert_eq!(app.hpo_data.trials[2].duration_secs, None);
    }

    #[test]
    fn convergence_curve_tracks_best() {
        let data = HpoData {
            study_id: 1,
            study_name: "test".into(),
            maximize: false,
            trials: vec![
                TrialInfo {
                    number: 0,
                    state: TrialState::Complete,
                    value: Some(0.5),
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
                TrialInfo {
                    number: 1,
                    state: TrialState::Pruned,
                    value: None,
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
                TrialInfo {
                    number: 2,
                    state: TrialState::Complete,
                    value: Some(0.3),
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
                TrialInfo {
                    number: 3,
                    state: TrialState::Complete,
                    value: Some(0.4),
                    params: vec![],
                    categorical_labels: vec![],
                    duration_secs: None,
                    group_name: None,
                },
            ],
            param_names: vec![],
            param_types: vec![],
            best_trial_idx: Some(2),
            total_trials_expected: None,
        };

        let app = HpoApp {
            db_path: PathBuf::new(),
            conn: Connection::open_in_memory().unwrap(),
            hpo_data: data,
            best_trial_metrics: vec![],
            best_trial_log: LogState {
                log_scale: false,
                has_nonpositive: false,
                symlog_c: 1.0,
            },
            detail_metrics: vec![],
            detail_log: LogState {
                log_scale: false,
                has_nonpositive: false,
                symlog_c: 1.0,
            },
            active_tab: 0,
            log_y: false,
            log_x: false,
            selected_trial: 0,
            trial_detail_mode: false,
            y_bounds: None,
            interval: Duration::from_secs(1),
            last_db_poll: Instant::now(),
            data_version: None,
            last_best_csv_modified: None,
            last_detail_csv_modified: None,
        };

        let curve = app.convergence_curve();
        // trial 0: 0.5, trial 2: 0.3, trial 3: still 0.3
        assert_eq!(curve, vec![(0.0, 0.5), (2.0, 0.3), (3.0, 0.3)]);
        let mut maximizer = app;
        maximizer.hpo_data.maximize = true;
        assert_eq!(maximizer.convergence_curve()[1], (2.0, 0.5));
    }
}
