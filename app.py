import streamlit as st
import torch
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import logic

# Config
st.set_page_config(page_title="StudioAI", layout="wide", page_icon="🎨")

# Load Models
@st.cache_resource
def get_models():
    return logic.load_models_cached()

try:
    pipe_txt2img, pipe_img2img = get_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

st.title("🎨 StudioAI: Generative Image Suite")

# Sidebar settings
with st.sidebar:
    st.header("⚙️ Parameters")
    steps = st.slider("Steps", 15, 50, 30)
    cfg = st.slider("Guidance Scale (CFG)", 1.0, 20.0, 7.5)
    seed = st.number_input("Seed", value=42)
    scheduler_name = st.selectbox("Scheduler", ["Euler A", "DPM++", "DDIM"])
    num_images = st.slider("Batch Size", 1, 4, 2)

    st.divider()
    if st.button("🧹 Clear Memory"):
        logic.flush_memory()
        st.toast("Memory Cleared!")

# Session State Init
if 'generated_images' not in st.session_state:
    st.session_state['generated_images'] = []
if 'current_image' not in st.session_state:
    st.session_state['current_image'] = None

# UI Tabs
tab_gen, tab_edit = st.tabs(["✨ Generate", "🛠️ Edit"])

# === TAB 1: GENERATE ===
with tab_gen:
    col_in, col_out = st.columns([1, 1], gap="large")

    with col_in:
        st.subheader("Prompt Input")
        with st.form("gen_form"):
            prompt = st.text_area("Positive Prompt", "cyberpunk city, neon lights, 8k masterpiece")
            neg_prompt = st.text_input("Negative Prompt", "blurry, low quality, distorted")
            submit_gen = st.form_submit_button("🚀 Generate Images", type="primary")

        if submit_gen:
            with st.spinner("Generating..."):
                logic.flush_memory()
                images = logic.generate_image(
                    pipe_txt2img, prompt, neg_prompt, seed, steps, cfg, num_images, scheduler_name
                )
                st.session_state['generated_images'] = images
                if images:
                    st.session_state['current_image'] = images[0]
            st.rerun()

    with col_out:
        st.subheader("Results")
        if st.session_state['generated_images']:
            cols = st.columns(2)
            for idx, img in enumerate(st.session_state['generated_images']):
                with cols[idx % 2]:
                    st.image(img, caption=f"Image {idx+1}", use_column_width=True)
                    if st.button(f"Select Image {idx+1}", key=f"sel_{idx}"):
                        st.session_state['current_image'] = img
                        st.toast(f"Image {idx+1} selected for editing!")
        else:
            st.info("Images will appear here.")

# === TAB 2: EDIT ===
with tab_edit:
    if st.session_state['current_image']:
        img = st.session_state['current_image']
        w, h = img.size

        mode = st.radio("Select Mode", ["Inpainting", "Outpainting"], horizontal=True)
        st.divider()

        if mode == "Inpainting":
            c_tool, c_view = st.columns([1, 1], gap="large")

            with c_tool:
                st.write("**Draw Mask (White area will be edited):**")
                display_size = 512
                canvas = st_canvas(
                    fill_color="rgba(255, 255, 255, 1.0)",
                    stroke_width=25,
                    stroke_color="#FFFFFF",
                    background_image=img.resize((display_size, display_size)),
                    height=display_size,
                    width=display_size,
                    drawing_mode="freedraw",
                    update_streamlit=True,
                    key="inpaint_canvas"
                )

            with c_view:
                st.write("**Inpainting Settings:**")
                prompt_edit = st.text_input("New Prompt", "cute cat sitting")
                strength = st.slider("Strength", 0.5, 1.0, 0.95)
                st.caption("Higher strength = more change in the masked area")

                if st.button("⚡ Run Inpainting", type="primary"):
                    if canvas.image_data is not None:
                        has_drawing = np.any(canvas.image_data[:, :, 3] > 0)
                        if has_drawing:
                            with st.spinner("Inpainting... (this takes ~15 seconds)"):
                                logic.flush_memory()
                                mask = logic.create_mask_from_canvas(canvas.image_data)
                                
                                # Use the BULLETPROOF fallback composite method
                                res = logic.run_inpainting_fallback(
                                    pipe_img2img, img, mask, prompt_edit, strength
                                )
                                
                                res = res.resize((w, h))
                                st.session_state['current_image'] = res
                                
                            st.success("Inpainting complete! The image has been updated.")
                            st.rerun()
                        else:
                            st.warning("⚠️ You haven't drawn anything! Please draw a white mask on the image first.")
                    else:
                        st.warning("Canvas not ready. Please try again.")

        elif mode == "Outpainting":
            c_view, c_ctrl = st.columns([1, 1], gap="large")
            with c_view:
                st.image(img, caption="Current Image", use_column_width=True)

            with c_ctrl:
                st.info("This will expand the image by 128px on all sides.")
                out_prompt = st.text_input("Description of the full scene", "extended background, high quality, 8k")
                if st.button("🔍 Zoom Out (Outpainting)"):
                    with st.spinner("Expanding Canvas..."):
                        logic.flush_memory()
                        canvas_img, mask = logic.prepare_outpainting(img)
                        res = logic.run_inpainting_fallback(
                            pipe_img2img, canvas_img, mask, out_prompt, 1.0
                        )
                        res = res.resize((w + 256, h + 256))
                        st.session_state['current_image'] = res
                        st.success("Canvas Expanded!")
                        st.rerun()
    else:
        st.info("Please generate an image in the 'Generate' tab first.")
