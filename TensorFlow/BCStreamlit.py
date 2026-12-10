
import streamlit as st
import numpy as np
import cv2
import os
import tensorflow as tf
import subprocess
from sklearn.model_selection import train_test_split

st.set_page_config(
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Binary Classification", text_alignment="center")

col1, col2 = st.columns(2)

with col1:
    st.write("Select First path")
    if st.button("Select Path", key="path1"):
        path1 = subprocess.check_output(
            ["powershell.exe", "-Command",
            "Add-Type -AssemblyName System.Windows.Forms; $f=New-Object System.Windows.Forms.FolderBrowserDialog; if($f.ShowDialog() -eq 'OK'){$f.SelectedPath}"],
            text=True
        ).strip()

        if path1:
            path1 = subprocess.check_output(["wslpath", "-u", path1], text=True).strip()
            st.session_state.selected_path1 = path1

    if "selected_path1" in st.session_state:
        st.write("Selected Path : ", st.session_state.selected_path1)

with col2:
    st.write("Select Second path")
    if st.button("Select Path", key="path2"):
        path2 = subprocess.check_output(
            ["powershell.exe", "-Command",
            "Add-Type -AssemblyName System.Windows.Forms; $f=New-Object -ComObject Shell.Application; $f.BrowseForFolder(0,'Select Folder',0,0).Self.Path"],
            text=True
        ).strip()

        if path2:
            path2 = subprocess.check_output(["wslpath", "-u", path2], text=True).strip()
            st.session_state.selected_path2 = path2

    if "selected_path2" in st.session_state:
        st.write("Selected Path : ", st.session_state.selected_path2)

if "selected_path1" in st.session_state and  "selected_path2" in st.session_state:

    path1 = st.session_state.get("selected_path1")
    path2 = st.session_state.get("selected_path2")

    X = []
    Y = []
    st.warning("Images are loading.....")

    for file in os.listdir(path1):
        img = cv2.imread(path1 + '/' + file)
        img = cv2.cvtColor(cv2.resize(img, (50, 50)), cv2.COLOR_BGR2RGB)
        X.append((img / 255.0).flatten())
        Y.append(0)

    for file in os.listdir(path2):
        img = cv2.imread(path2 + '/' + file)
        img = cv2.cvtColor(cv2.resize(img, (50, 50)), cv2.COLOR_BGR2RGB)
        X.append((img / 255.0).flatten())
        Y.append(1)

    st.success("Images loading completed.....")

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(7500,)),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    progress = st.progress(0)
    status = st.empty()

    class StreamlitCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress.progress((epoch + 1) / self.params['epochs'])

            status.write(
                f"Epoch: {epoch + 1}/{self.params['epochs']} | "
                f"Accuracy: {logs['accuracy']:.4f} | "
                f"Loss: {logs['loss']:.4f}"
            )

    if st.session_state.get("trained_on") != (path1, path2):
        model.fit(X_train, Y_train, epochs=100, verbose=0, callbacks=[StreamlitCallback()])
        st.session_state.model = model
        st.session_state.trained_on = (path1, path2)
    model = st.session_state.model

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        test_img = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        test_img = cv2.cvtColor(cv2.resize(test_img, (50, 50)), cv2.COLOR_BGR2RGB)
        test_img = np.array([test_img.flatten() / 255.0], dtype=np.float32)

        prediction = model.predict(test_img)
        st.success(f"Prediction Value : {prediction[0][0]:.4f}")
        if prediction[0][0] > 0.5:
            st.write("Output : Path2")
        else:
            st.write("Output : Path1")