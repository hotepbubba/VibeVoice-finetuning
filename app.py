import gradio as gr
import subprocess
import os

def start_and_log_training(
    model_name_or_path, train_jsonl, output_dir, num_train_epochs,
    learning_rate, per_device_train_batch_size, gradient_accumulation_steps,
    lora_r, lora_alpha, lora_target_modules,
    diffusion_loss_weight, ce_loss_weight,
    bf16, gradient_checkpointing,
    process_state # gr.State
):
    """
    Starts the training process and yields logs in real-time using a generator.
    Manages the process via gr.State to allow for stopping.
    """

    # --- UI Updates for Start ---
    yield {
        log_output: "Preparing to start training...",
        start_button: gr.update(visible=False),
        stop_button: gr.update(visible=True),
        process_state: None
    }

    # --- Input Validation ---
    if not train_jsonl or not os.path.exists(train_jsonl):
        yield {log_output: "Error: Training data path is invalid or does not exist."}
        return
    if not model_name_or_path:
        yield {log_output: "Error: Model Name or Path is required."}
        return
    if not output_dir:
        yield {log_output: "Error: Output Directory is required."}
        return

    # --- Command Construction ---
    command = [
        "python", "-m", "src.finetune_vibevoice_lora",
        "--model_name_or_path", model_name_or_path,
        "--processor_name_or_path", "src/vibevoice/processor",
        "--train_jsonl", train_jsonl,
        "--output_dir", output_dir,
        "--num_train_epochs", str(int(num_train_epochs)),
        "--learning_rate", str(learning_rate),
        "--per_device_train_batch_size", str(int(per_device_train_batch_size)),
        "--gradient_accumulation_steps", str(int(gradient_accumulation_steps)),
        "--lora_r", str(int(lora_r)),
        "--lora_alpha", str(int(lora_alpha)),
        "--lora_target_modules", lora_target_modules,
        "--diffusion_loss_weight", str(diffusion_loss_weight),
        "--ce_loss_weight", str(ce_loss_weight),
        "--remove_unused_columns", "False",
        "--do_train", "--gradient_clipping", "--logging_steps", "10",
        "--save_steps", "100", "--report_to", "none"
    ]
    if bf16: command.append("--bf16")
    if gradient_checkpointing: command.append("--gradient_checkpointing")

    log_history = f"Starting training with command:\n{' '.join(command)}\n\n"
    yield {log_output: log_history}

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        yield {process_state: process} # Store process in state

        # Stream output line by line
        for line in iter(process.stdout.readline, ''):
            log_history += line
            yield {log_output: log_history, process_state: process}

        process.stdout.close()
        return_code = process.wait()

        if return_code == 0:
            log_history += "\n--- Training completed successfully! ---"
        else:
            log_history += f"\n--- Training failed with exit code {return_code}. ---"

    except Exception as e:
        log_history += f"\n--- An error occurred: {e} ---"
    finally:
        # --- Final UI State Update ---
        yield {
            log_output: log_history,
            start_button: gr.update(visible=True),
            stop_button: gr.update(visible=False),
            process_state: None
        }

def stop_training_process(process_state):
    """Stops the currently running training process using the handle from gr.State."""
    log_update = ""
    if process_state and process_state.poll() is None:
        log_update = "\n--- Sending stop signal to training process ---\n"
        process_state.terminate()
        try:
            process_state.wait(timeout=10)
            log_update += "--- Training process terminated. ---"
        except subprocess.TimeoutExpired:
            log_update += "--- Process did not terminate in time, killing. ---"
            process_state.kill()
    else:
        log_update = "\n--- No active training process to stop. ---"

    return {
        log_output: gr.update(value=log_update, append=True),
        start_button: gr.update(visible=True),
        stop_button: gr.update(visible=False),
        process_state: None
    }

# --- Gradio UI ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# VibeVoice LoRA Trainer")
    gr.Markdown("A user-friendly interface for fine-tuning VibeVoice models with LoRA on Windows.")

    process_state = gr.State()

    with gr.Tabs():
        with gr.TabItem("Train"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("## Basic Settings")
                    model_name_or_path = gr.Textbox(label="Model Name or Path", value="aoi-ot/VibeVoice-Large")
                    train_jsonl = gr.Textbox(label="Training Data Path (.jsonl)", placeholder="e.g., C:\\Users\\user\\data\\prompts.jsonl")
                    output_dir = gr.Textbox(label="Output Directory", value="output_finetune")
                    num_train_epochs = gr.Number(label="Number of Training Epochs", value=5, precision=0)

                    with gr.Accordion("Advanced Settings", open=False):
                        gr.Markdown("### Training Hyperparameters")
                        learning_rate = gr.Number(label="Learning Rate", value=2.5e-5)
                        per_device_train_batch_size = gr.Number(label="Batch Size", value=8, precision=0)
                        gradient_accumulation_steps = gr.Number(label="Gradient Accumulation Steps", value=16, precision=0)

                        gr.Markdown("### LoRA Configuration")
                        lora_r = gr.Number(label="LoRA Rank (r)", value=8, precision=0)
                        lora_alpha = gr.Number(label="LoRA Alpha", value=32, precision=0)
                        lora_target_modules = gr.Textbox(label="LoRA Target Modules", value="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

                        gr.Markdown("### Loss Weights")
                        diffusion_loss_weight = gr.Number(label="Diffusion Loss Weight", value=1.4)
                        ce_loss_weight = gr.Number(label="CE Loss Weight", value=0.04)

                        gr.Markdown("### Other Settings")
                        bf16 = gr.Checkbox(label="Enable bf16 Mixed-Precision", value=True)
                        gradient_checkpointing = gr.Checkbox(label="Enable Gradient Checkpointing", value=False)

                with gr.Column(scale=3):
                    gr.Markdown("## Training Log")
                    log_output = gr.Textbox(label="Logs", lines=25, max_lines=25, interactive=False, autoscroll=True)
                    start_button = gr.Button("Start Training", variant="primary")
                    stop_button = gr.Button("Stop Training", variant="stop", visible=False)

    all_inputs = [
        model_name_or_path, train_jsonl, output_dir, num_train_epochs,
        learning_rate, per_device_train_batch_size, gradient_accumulation_steps,
        lora_r, lora_alpha, lora_target_modules,
        diffusion_loss_weight, ce_loss_weight,
        bf16, gradient_checkpointing,
        process_state
    ]

    all_outputs = [log_output, start_button, stop_button, process_state]

    start_event = start_button.click(
        fn=start_and_log_training,
        inputs=all_inputs,
        outputs=all_outputs,
    )

    stop_button.click(
        fn=stop_training_process,
        inputs=[process_state],
        outputs=all_outputs,
        cancels=[start_event],
        show_progress="hidden"
    )

if __name__ == "__main__":
    demo.launch()