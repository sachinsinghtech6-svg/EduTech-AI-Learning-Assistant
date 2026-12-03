"use strict";

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-toggle-password]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = document.querySelector(button.dataset.togglePassword);
      if (!input) return;

      const showPassword = input.type === "password";
      input.type = showPassword ? "text" : "password";
      button.textContent = showPassword ? "Hide" : "Show";
      button.setAttribute("aria-pressed", String(showPassword));
      button.setAttribute("aria-label", `${showPassword ? "Hide" : "Show"} password`);
    });
  });

  document.querySelectorAll("form[data-loading-form]").forEach((form) => {
    form.addEventListener("submit", (event) => {
      if (form.matches("[data-upload-form]")) return;
      const confirmation = form.dataset.confirmSubmit;
      if (confirmation && !window.confirm(confirmation)) {
        event.preventDefault();
        return;
      }
      form.querySelectorAll('button[type="submit"]').forEach((button) => {
        if (button.disabled) return;
        button.disabled = true;
        button.textContent = button.dataset.loadingText || "Please wait…";
        button.setAttribute("aria-busy", "true");
      });
    });
  });

  document.querySelectorAll("form[data-upload-form]").forEach((form) => {
    const input = form.querySelector('input[type="file"]');
    const dropzone = form.querySelector("[data-pdf-dropzone]");
    const selection = form.querySelector("[data-pdf-selection]");
    const progress = form.querySelector("[data-upload-progress]");
    const status = form.querySelector("[data-upload-status]");
    const percent = form.querySelector("[data-upload-percent]");
    const bar = form.querySelector("[data-upload-bar]");
    const progressTrack = form.querySelector('[role="progressbar"]');
    const submitButton = form.querySelector('button[type="submit"]');
    if (!input || !submitButton) return;

    const maxBytes = Number(form.dataset.maxBytes) || 0;
    const formatSize = (bytes) => {
      if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    };
    const validateFile = () => {
      const file = input.files && input.files[0];
      let message = "";
      if (!file) message = "Choose a PDF file to upload.";
      else if (!file.name.toLowerCase().endsWith(".pdf")) message = "Choose a file with a .pdf extension.";
      else if (maxBytes && file.size > maxBytes) message = `This file exceeds the ${formatSize(maxBytes)} upload limit.`;

      input.setCustomValidity(message);
      if (selection) {
        selection.textContent = message || (file ? `${file.name} · ${formatSize(file.size)}` : "No file selected.");
        selection.classList.toggle("text-danger", Boolean(message));
      }
      return !message;
    };

    input.addEventListener("change", validateFile);
    if (dropzone) {
      ["dragenter", "dragover"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (event) => {
          event.preventDefault();
          dropzone.classList.add("is-dragging");
        });
      });
      ["dragleave", "dragend"].forEach((eventName) => {
        dropzone.addEventListener(eventName, () => dropzone.classList.remove("is-dragging"));
      });
      dropzone.addEventListener("drop", (event) => {
        event.preventDefault();
        dropzone.classList.remove("is-dragging");
        const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
        if (!file) return;
        const transfer = new DataTransfer();
        transfer.items.add(file);
        input.files = transfer.files;
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
    }

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (form.dataset.uploading === "true") return;
      if (!validateFile() || !form.reportValidity()) return;

      form.dataset.uploading = "true";
      submitButton.disabled = true;
      submitButton.setAttribute("aria-busy", "true");
      submitButton.textContent = submitButton.dataset.loadingText || "Uploading…";
      if (progress) progress.hidden = false;
      if (status) status.textContent = "Uploading your PDF…";
      if (percent) percent.textContent = "0%";
      if (bar) bar.style.width = "0%";
      if (progressTrack) progressTrack.setAttribute("aria-valuenow", "0");

      const xhr = new XMLHttpRequest();
      xhr.open("POST", form.action || window.location.href);
      xhr.upload.addEventListener("progress", (uploadEvent) => {
        if (!uploadEvent.lengthComputable) return;
        const value = Math.min(100, Math.round((uploadEvent.loaded / uploadEvent.total) * 100));
        if (bar) bar.style.width = `${value}%`;
        if (percent) percent.textContent = `${value}%`;
        if (progressTrack) progressTrack.setAttribute("aria-valuenow", String(value));
        if (status) status.textContent = value >= 100
          ? "PDF received. Extracting text and preparing study chunks…"
          : "Uploading your PDF…";
      });
      xhr.addEventListener("load", () => {
        const target = new URL(xhr.responseURL || form.action || window.location.href, window.location.href);
        if (xhr.status >= 200 && xhr.status < 400 && target.origin === window.location.origin) {
          if (status) status.textContent = "Processing finished. Refreshing your library…";
          if (bar) bar.style.width = "100%";
          window.location.assign(target.href);
          return;
        }
        restoreForm("The upload could not be completed. Check the PDF and try again.");
      });
      xhr.addEventListener("error", () => restoreForm("A network error interrupted the upload. Please try again."));
      xhr.addEventListener("abort", () => restoreForm("The upload was cancelled. You can try again."));
      xhr.send(new FormData(form));

      function restoreForm(message) {
        form.dataset.uploading = "false";
        submitButton.disabled = false;
        submitButton.removeAttribute("aria-busy");
        submitButton.textContent = "Upload and process";
        if (status) status.textContent = message;
        if (percent) percent.textContent = "";
        if (bar) bar.style.width = "0%";
        if (progressTrack) progressTrack.setAttribute("aria-valuenow", "0");
      }
    });
  });
});
