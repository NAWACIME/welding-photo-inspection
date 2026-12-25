/**
 * app.js
 * Mengelola navigasi responsif sidebar dan status ketersediaan model TensorFlow.js.
 */

document.addEventListener("DOMContentLoaded", () => {
  initSidebarToggle();
  checkModelAvailability();
});

/**
 * Menginisialisasi tombol buka/tutup sidebar untuk tampilan desktop maupun mobile/tablet.
 */
function initSidebarToggle() {
  const menuToggle = document.getElementById("menuToggle");
  const sidebar = document.getElementById("sidebar");
  const overlay = document.getElementById("sidebarOverlay");
  const layout = document.querySelector(".app-layout");

  if (!menuToggle || !sidebar || !overlay) return;

  const isMobile = () => window.innerWidth <= 768;

  const updateToggleMeta = () => {
    if (isMobile()) {
      const opened = sidebar.classList.contains("open");
      menuToggle.setAttribute("aria-expanded", String(opened));
      menuToggle.setAttribute("title", opened ? "Tutup Sidebar" : "Buka Sidebar");
      menuToggle.setAttribute("aria-label", opened ? "Tutup Sidebar" : "Buka Sidebar");
    } else if (layout) {
      const collapsed = layout.classList.contains("sidebar-collapsed");
      menuToggle.setAttribute("aria-expanded", String(!collapsed));
      menuToggle.setAttribute("title", collapsed ? "Buka Sidebar" : "Tutup Sidebar");
      menuToggle.setAttribute("aria-label", collapsed ? "Buka Sidebar" : "Tutup Sidebar");
    }
  };

  if (layout && localStorage.getItem("wpi_sidebar_collapsed") === "true" && !isMobile()) {
    layout.classList.add("sidebar-collapsed");
  }
  updateToggleMeta();

  const closeMobileSidebar = () => {
    sidebar.classList.remove("open");
    overlay.classList.remove("open");
    updateToggleMeta();
  };

  menuToggle.addEventListener("click", () => {
    if (isMobile()) {
      sidebar.classList.toggle("open");
      overlay.classList.toggle("open");
    } else if (layout) {
      const collapsed = layout.classList.toggle("sidebar-collapsed");
      localStorage.setItem("wpi_sidebar_collapsed", String(collapsed));
    }
    updateToggleMeta();
  });

  overlay.addEventListener("click", closeMobileSidebar);
  window.addEventListener("resize", updateToggleMeta);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && isMobile() && sidebar.classList.contains("open")) {
      closeMobileSidebar();
    }
  });
}

/**
 * Memeriksa apakah file model.json TensorFlow.js sudah tersedia di direktori model/.
 * Tidak memalsukan status siap apabila model belum dilatih/dikonversi.
 */
async function checkModelAvailability() {
  const statusBadge = document.getElementById("modelStatusBadge");
  const statusDot = document.getElementById("modelStatusDot");
  const statusText = document.getElementById("modelStatusText");
  const dashboardModelStatus = document.getElementById("dashboardModelStatus");

  if (!statusBadge && !dashboardModelStatus) return;

  try {
    const [roiRes, valRes] = await Promise.all([
      fetch("model/roi_tfjs/model.json", { method: "HEAD" }),
      fetch("model/validator_tfjs/model.json", { method: "HEAD" })
    ]);
    let response = roiRes;
    let labelPath = "model/roi_tfjs/model.json";
    if (!response.ok) {
      response = await fetch("model/tensorflowjs/model.json", { method: "HEAD" });
      labelPath = "model/tensorflowjs/model.json";
    }
    if (response.ok) {
      if (statusDot) statusDot.classList.add("ready");
      if (statusText) statusText.textContent = valRes.ok ? "Validator & CNN Siap" : "Model TF.js Siap";
      if (dashboardModelStatus) {
        dashboardModelStatus.textContent = valRes.ok
          ? `Tersedia (${labelPath} + validator_tfjs)`
          : `Tersedia (${labelPath})`;
      }
    } else {
      throw new Error("Model belum tersedia");
    }
  } catch (err) {
    if (statusDot) statusDot.classList.remove("ready");
    if (statusText) statusText.textContent = "Model Belum Dilatih";
    if (dashboardModelStatus) {
      dashboardModelStatus.textContent = "Belum Tersedia (Jalankan notebook welding_cnn.ipynb)";
    }
  }
}
