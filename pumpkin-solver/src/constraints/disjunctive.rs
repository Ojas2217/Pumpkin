    use std::fmt::Debug;
    use crate::engine::propagation::{EnqueueDecision, LocalId, PropagationContextMut, Propagator, PropagatorInitialisationContext};
    use super::Constraint;
    use crate::{predicate, pumpkin_assert_simple, ConstraintOperationError, Solver};
    use crate::variables::{IntegerVariable, Literal, TransformableVariable};
    use std::collections::VecDeque;
    use std::fs::{File, OpenOptions};
    use std::io::{Read, Write};
    use std::num::NonZero;
    use std::ops::Deref;
    use enumset::enum_set;
    use crate::basic_types::{Inconsistency, PropagationStatusCP, PropositionalConjunction};
    use crate::constraints::tree::ThetaLambdaTree;
    use crate::engine::{DomainEvents, IntDomainEvent};
    use crate::engine::opaque_domain_event::OpaqueDomainEvent;
    use crate::engine::propagation::contexts::PropagationContextWithTrailedValues;

    /// Creates the [Disjunctive](https://sofdem.github.io/gccat/gccat/Cdisjunctive.html) [`Constraint`].
    ///
    /// This constraint ensures that at no point in time the provided task can overlap. This can be
    /// seen as a special case of the `cumulative` constraint with capacity 1.
    ///
    /// The length of `start_times` and `durations` should be the same; if
    /// this is not the case then this method will panic.
    pub fn disjunctive<StartTimes, Durations>(
        start_times: StartTimes,
        durations: Durations,
    ) -> impl Constraint
    where
        StartTimes: IntoIterator,
        StartTimes::Item: IntegerVariable + Debug + 'static,
        StartTimes::IntoIter: ExactSizeIterator,
        Durations: IntoIterator<Item = i32>,
        Durations::IntoIter: ExactSizeIterator,
    {
        let start_times = start_times.into_iter().collect::<Vec<_>>();
        let durations = durations.into_iter().collect::<Vec<_>>();

        pumpkin_assert_simple!(start_times.len() == durations.len());

        Disjunctive::new(start_times, durations)
    }

    pub(crate) struct DisjunctiveTask<Var: IntegerVariable + 'static> {
        pub(crate) start_times: Var,
        pub(crate) duration: i32,
        pub(crate) local_id: LocalId,
    }

    pub(crate) struct Disjunctive<Var: IntegerVariable + 'static> {
        pub(crate) tasks: Vec<DisjunctiveTask<Var>>,
        pub(crate) reverse_tasks: Vec<DisjunctiveTask<<<Var as IntegerVariable>::AffineView as IntegerVariable>::AffineView>>,
    }

    pub(crate) enum ExplanationType{
        Naive,
        Overload,
        EdgeFinding,
    }

    impl<Var: IntegerVariable + 'static> Disjunctive<Var> {
        pub(super) fn new(tasks: Vec<Var>, durations: Vec<i32>) -> Self {
            let n = tasks.len();
            let mut disjunctive_tasks = Vec::with_capacity(n);
            let mut reverse_tasks = Vec::with_capacity(n);
            for i in 0..n {
                disjunctive_tasks.push(DisjunctiveTask{
                    start_times: tasks[i].clone(),
                    duration: durations[i],
                    local_id: LocalId::from(i as u32)
                });
                reverse_tasks.push(DisjunctiveTask{
                    start_times: tasks[i].offset(durations[i]).scaled(-1),
                    duration: durations[i],
                    local_id: LocalId::from(i as u32)
                });
            }
            Self {
                tasks: disjunctive_tasks,
                reverse_tasks,
            }
        }
    }

    impl<Var: IntegerVariable + 'static> Constraint for Disjunctive<Var> {
        fn post(self, solver: &mut Solver, tag: Option<NonZero<u32>>) -> Result<(), ConstraintOperationError> {
            DisjunctivePropagator::new(self.tasks, self.reverse_tasks).post(solver, tag)
        }

        fn implied_by(self, solver: &mut Solver, reification_literal: Literal, tag: Option<NonZero<u32>>) -> Result<(), ConstraintOperationError> {
            DisjunctivePropagator::new(self.tasks, self.reverse_tasks).implied_by(solver, reification_literal, tag)
        }
    }

    pub(crate) struct DisjunctivePropagator<Var: IntegerVariable + 'static> {
        pub(crate) tasks: Vec<DisjunctiveTask<Var>>,
        pub(crate) reverse_tasks: Vec<DisjunctiveTask<<<Var as IntegerVariable>::AffineView as IntegerVariable>::AffineView>>,
    }

    impl<Var: IntegerVariable + 'static> DisjunctivePropagator<Var> {
        pub(crate) fn new(tasks: Vec<DisjunctiveTask<Var>>, reverse_tasks: Vec<DisjunctiveTask<<<Var as IntegerVariable>::AffineView as IntegerVariable>::AffineView>>) -> Self {
            Self {
                tasks,
                reverse_tasks,
            }
        }

        pub(crate) fn from_vectors(start_times: Vec<Var>, durations: Vec<i32>) -> Self {
            let disj = Disjunctive::new(start_times, durations);
            Self {
                tasks: disj.tasks,
                reverse_tasks: disj.reverse_tasks,
            }
        }
    }

    impl<Var: IntegerVariable + 'static> Propagator for DisjunctivePropagator<Var> {
        fn name(&self) -> &str {
            "Disjunctive-Edge-Finding"
        }
        fn debug_propagate_from_scratch(&self, mut context: PropagationContextMut) -> PropagationStatusCP {
            let first_result = edge_finding(&self.tasks, &mut context);
            if first_result.is_err() {
                return first_result;
            }
            edge_finding(&self.reverse_tasks, &mut context)
        }

        fn propagate(&mut self, mut context: PropagationContextMut) -> PropagationStatusCP {
            let first_result = edge_finding(&self.tasks, &mut context);
            if first_result.is_err() {
                return first_result;
            }
            edge_finding(&self.reverse_tasks, &mut context)
        }

        fn notify(&mut self, _context: PropagationContextWithTrailedValues, _local_id: LocalId, _event: OpaqueDomainEvent) -> EnqueueDecision {
            EnqueueDecision::Enqueue
        }

        fn initialise_at_root(&mut self, context: &mut PropagatorInitialisationContext) -> Result<(), PropositionalConjunction> {
            self.tasks.iter().for_each(|task| {
                let _ = context.register(
                    task.start_times.clone(),
                    DomainEvents::BOUNDS,
                    task.local_id,
                );
            });
            Ok(())
        }
    }

    fn compute_overload_explanation<Var: IntegerVariable + 'static>(
        tree: ThetaLambdaTree<Var>,
        lct: i32,
        context: &mut PropagationContextMut
    ) -> PropagationStatusCP{
        let mut tasks = tree.get_all_theta();
        let mut est = tasks[0].0.lower_bound(context.assignments);
        let mut sum_p = tree.sum_p();
        let mut delta = sum_p - (lct - est) - 1;
        for i in 0..(tasks.len()-1) {
            if delta >= 0 {
                break;
            }
            let (_,d,b) = tasks[i];
            if !b {
                continue;
            } else {
                tasks[i].2 = false;
                sum_p -= d;
                est = tasks[i+1].0.lower_bound(context.assignments);
                delta = sum_p - (lct - est) - 1;
            }
        }
        let mut offset_left = delta / 2;
        if est >= 0 && est - offset_left < 0 {
            offset_left = est;
        }
        let mut offset_right = delta - offset_left;
        if est < 0 && lct + offset_right > 0 {
            offset_left += lct + offset_right;
            offset_right = lct;
        }
        let reason = tasks.iter().flat_map(|(t,d,b)| {
            if *b {
                vec!(
                    predicate![t >= est - offset_left],
                    predicate![t <= lct + offset_right - d]
                )
            } else {
                vec!()
            }
        }).collect::<PropositionalConjunction>();
        Err(Inconsistency::Conflict(reason))
    }

    fn compute_edge_finding_explanations<Var: IntegerVariable + 'static>(
        tree: &ThetaLambdaTree<Var>,
        curr_task: &Var,
        curr_task_p: i32,
        new_lb: i32,
        context: &mut PropagationContextMut,
        lct: i32,
    ) -> PropositionalConjunction {
        let mut tasks = tree.get_all_theta();
        let curr_task_lb = curr_task.lower_bound(context.assignments);
        let mut i = 0;
        let mut sum_p = tree.sum_p();
        let mut delta = std::cmp::min(curr_task_lb, tasks[i].0.lower_bound(context.assignments)) + sum_p + curr_task_p;
        while i < tasks.len() && delta <= lct {
            sum_p -= tasks[i].1;
            i += 1;
            if i == tasks.len() {
                break;
            }
            delta = std::cmp::min(curr_task_lb, tasks[i].0.lower_bound(context.assignments)) + sum_p + curr_task_p;
        }
        if i == tasks.len() {
            panic!("Omega should not be empty.")
        }

        let mut j = i;
        let mut sum_p_prime = sum_p;
        while j < tasks.len() {
            if tree.ect() == tasks[j].0.lower_bound(context.assignments) + sum_p_prime {
                break;
            }
            sum_p_prime -= tasks[j].1;
            j += 1;
        }
        if j == tasks.len() {
            panic! ("Omega' should not be empty.");
        }
        let mut reason = PropositionalConjunction::new(vec![]);
        let r = std::cmp::min(curr_task_lb, tasks[i].0.lower_bound(context.assignments));
        for it in i..tasks.len() {
            let (t, d, _) = tasks[it];
            if it < j { // Omega
                reason.add(predicate![t >= r]);
            } else {
                reason.add(predicate![t >= std::cmp::max(new_lb - sum_p_prime, r)])
            }
            reason.add(predicate![t <= r + sum_p + curr_task_p - 1 - d]);
        }
        reason.add(predicate![curr_task >= r]);

        reason
    }

    fn compute_naive_explanation<Var: IntegerVariable + 'static>(
        theta_tasks: &Vec<&Var>,
        context: &PropagationContextMut,
    )->PropositionalConjunction{

        let reason = theta_tasks.iter().flat_map(|(t)| {
                vec!(
                    predicate![t >= t.lower_bound(context.assignments)],
                    predicate![t <= t.upper_bound(context.assignments)]
                )

        }).collect::<PropositionalConjunction>();
        reason
    }
    fn edge_finding<Var: IntegerVariable + 'static> (
        tasks_init: &Vec<DisjunctiveTask<Var>>,
        context: &mut PropagationContextMut,
    ) -> PropagationStatusCP
    {
        let mut tasks = tasks_init.iter().map(|task|
            (task.start_times.clone(), task.duration)
        ).collect::<Vec<_>>();

        tasks.sort_by_key(|(t,d)| -(t.upper_bound(context.assignments) + d));

        let mut tree = ThetaLambdaTree::from_disjunctive(&tasks_init, context.assignments);
        let mut deque: VecDeque<(Var, i32)> = tasks.into_iter().collect();
        let mut j = deque.pop_front().unwrap();
        let mut lct_j;

        let explanation_type = ExplanationType::EdgeFinding; //manually set explanation type here

        let theta_tasks_owned: Vec<Var> = tree.get_all_theta()
            .into_iter()
            .map(|(t, _, _)| t.clone())
            .collect();

        let theta_tasks: Vec<&Var> = theta_tasks_owned.iter().collect();
        let naive_reason = compute_naive_explanation(&theta_tasks,context);

        while deque.len() > 0 {
            lct_j = j.0.upper_bound(context.assignments) + j.1;
            if tree.ect() > lct_j {
                //conflict handling here
                match explanation_type {
                    ExplanationType::Naive => {
                        return Err(Inconsistency::Conflict(naive_reason));
                    }
                    ExplanationType::EdgeFinding |  ExplanationType::Overload =>{
                        return compute_overload_explanation(tree, lct_j, context);
                    }
                }

            }
            tree.convert_to_gray_id(j.0.domain_id());
            j = deque.pop_front().unwrap();
            lct_j = j.0.upper_bound(context.assignments) + j.1;
            while tree.ect_bar() > lct_j {
                if let Some((id, var, p)) = tree.responsible_ect_bar(0) {
                    let new_lb = tree.ect();
                    //bound tightening
                    if new_lb > var.lower_bound(context.assignments) {
                        match explanation_type {
                            ExplanationType::Naive | ExplanationType::Overload => {
                                context.set_lower_bound(var, new_lb, naive_reason.clone())?;
                            }
                            ExplanationType::EdgeFinding =>{
                                let reason = compute_edge_finding_explanations(&tree, var, p, new_lb, context, lct_j);
                                context.set_lower_bound(var, new_lb, reason)?;
                            }
                        }
                    }
                    tree.remove_from_lambda_id(*id);
                } else { break; }
            }
        }
        Ok(())

    }