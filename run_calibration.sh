#!/bin/bash
source .venv/bin/activate

for we in 0.1 0.5 1.0; do
    echo "---------------------------------"
    echo "Starting training for w_e = $we"
    echo "---------------------------------"
    python train.py env=single_guide_unicycle2 shaping=none obs=guided train.timesteps=50000 env.reward.cross_track_penalty=-$we
    
    sleep 2
    
    RUN_DIR=$(ls -td runs/single_guide_unicycle2_none_mlp_guided/* | head -n 1)
    CHECKPOINT="${RUN_DIR}/checkpoints/best_agent.pt"
    
    if [ -f "$CHECKPOINT" ]; then
        echo "Evaluating $CHECKPOINT"
        python evaluate.py eval.checkpoint=$CHECKPOINT
        
        if [ -f "episode.gif" ]; then
            mv episode.gif /home/rajarshi/.gemini/antigravity-cli/brain/c6c95836-da09-42af-bfaa-41f0a7ef966a/scratch/we_${we}.gif
            echo "Saved GIF for w_e = $we"
        fi
    else
        echo "Checkpoint not found for w_e = $we"
    fi
done
