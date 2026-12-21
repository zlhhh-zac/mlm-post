from transformers import TrainerCallback


class StopAt(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.global_step < self.step <= state.max_steps:
            raise ValueError("Stop must be ahead of the checkpoint and within scheduler horizon")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_training_stop = control.should_save = True
