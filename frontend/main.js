import './style.css';
import * as THREE from 'three';

// ============================================
// THREE.JS 3D BACKGROUND
// ============================================
function initThreeBackground() {
  const canvas = document.getElementById('bg-canvas');
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });

  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x0a0a0f, 1);

  camera.position.z = 30;

  // === Particles ===
  const particleCount = 1500;
  const particleGeometry = new THREE.BufferGeometry();
  const positions = new Float32Array(particleCount * 3);
  const colors = new Float32Array(particleCount * 3);
  const sizes = new Float32Array(particleCount);

  const colorPalette = [
    new THREE.Color(0x00f0ff),
    new THREE.Color(0x7c3aed),
    new THREE.Color(0xa78bfa),
    new THREE.Color(0x34d399),
    new THREE.Color(0xf472b6),
  ];

  for (let i = 0; i < particleCount; i++) {
    positions[i * 3] = (Math.random() - 0.5) * 80;
    positions[i * 3 + 1] = (Math.random() - 0.5) * 80;
    positions[i * 3 + 2] = (Math.random() - 0.5) * 80;

    const color = colorPalette[Math.floor(Math.random() * colorPalette.length)];
    colors[i * 3] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;

    sizes[i] = Math.random() * 2 + 0.5;
  }

  particleGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  particleGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  particleGeometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

  const particleMaterial = new THREE.PointsMaterial({
    size: 0.12,
    vertexColors: true,
    transparent: true,
    opacity: 0.6,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  });

  const particles = new THREE.Points(particleGeometry, particleMaterial);
  scene.add(particles);

  // === DNA/Vessel Helix ===
  const helixGroup = new THREE.Group();
  const helixPointCount = 200;
  const helixRadius = 8;
  const helixHeight = 50;

  const helixMaterial1 = new THREE.LineBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.2 });
  const helixMaterial2 = new THREE.LineBasicMaterial({ color: 0x7c3aed, transparent: true, opacity: 0.2 });

  const helixPoints1 = [];
  const helixPoints2 = [];

  for (let i = 0; i < helixPointCount; i++) {
    const t = (i / helixPointCount) * Math.PI * 6;
    const y = (i / helixPointCount) * helixHeight - helixHeight / 2;
    helixPoints1.push(new THREE.Vector3(Math.cos(t) * helixRadius, y, Math.sin(t) * helixRadius));
    helixPoints2.push(new THREE.Vector3(Math.cos(t + Math.PI) * helixRadius, y, Math.sin(t + Math.PI) * helixRadius));
  }

  const helixGeom1 = new THREE.BufferGeometry().setFromPoints(helixPoints1);
  const helixGeom2 = new THREE.BufferGeometry().setFromPoints(helixPoints2);

  helixGroup.add(new THREE.Line(helixGeom1, helixMaterial1));
  helixGroup.add(new THREE.Line(helixGeom2, helixMaterial2));

  // Cross bars
  for (let i = 0; i < helixPointCount; i += 10) {
    const barGeom = new THREE.BufferGeometry().setFromPoints([helixPoints1[i], helixPoints2[i]]);
    const barMat = new THREE.LineBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.08 });
    helixGroup.add(new THREE.Line(barGeom, barMat));
  }

  helixGroup.position.x = 20;
  helixGroup.rotation.z = 0.3;
  scene.add(helixGroup);

  // === Torus (retinal ring) ===
  const torusGeom = new THREE.TorusGeometry(12, 0.3, 16, 100);
  const torusMat = new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.08, wireframe: true });
  const torus = new THREE.Mesh(torusGeom, torusMat);
  torus.position.set(-15, 5, -10);
  scene.add(torus);

  const torusGeom2 = new THREE.TorusGeometry(8, 0.2, 16, 80);
  const torusMat2 = new THREE.MeshBasicMaterial({ color: 0x7c3aed, transparent: true, opacity: 0.06, wireframe: true });
  const torus2 = new THREE.Mesh(torusGeom2, torusMat2);
  torus2.position.set(-15, 5, -10);
  torus2.rotation.x = Math.PI / 2;
  scene.add(torus2);

  // === Floating Sphere (cell-like) ===
  const sphereGeom = new THREE.IcosahedronGeometry(5, 1);
  const sphereMat = new THREE.MeshBasicMaterial({ color: 0x7c3aed, transparent: true, opacity: 0.05, wireframe: true });
  const sphere = new THREE.Mesh(sphereGeom, sphereMat);
  sphere.position.set(25, -10, -15);
  scene.add(sphere);

  // === Mouse Interaction ===
  let mouseX = 0, mouseY = 0;
  const targetMouse = { x: 0, y: 0 };

  window.addEventListener('mousemove', (e) => {
    mouseX = (e.clientX / window.innerWidth - 0.5) * 2;
    mouseY = (e.clientY / window.innerHeight - 0.5) * 2;
  });

  // === Resize Handler ===
  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // === Animation Loop ===
  const clock = new THREE.Clock();

  function animate() {
    requestAnimationFrame(animate);
    const elapsed = clock.getElapsedTime();

    // Smooth mouse follow
    targetMouse.x += (mouseX - targetMouse.x) * 0.02;
    targetMouse.y += (mouseY - targetMouse.y) * 0.02;

    // Rotate particles
    particles.rotation.y = elapsed * 0.03 + targetMouse.x * 0.3;
    particles.rotation.x = elapsed * 0.01 + targetMouse.y * 0.2;

    // Animate particle positions slightly
    const posArray = particleGeometry.attributes.position.array;
    for (let i = 0; i < particleCount; i++) {
      const idx = i * 3 + 1;
      posArray[idx] += Math.sin(elapsed + i * 0.01) * 0.003;
    }
    particleGeometry.attributes.position.needsUpdate = true;

    // Helix rotation
    helixGroup.rotation.y = elapsed * 0.15;
    helixGroup.position.y = Math.sin(elapsed * 0.3) * 2;

    // Torus rotation
    torus.rotation.x = elapsed * 0.2;
    torus.rotation.y = elapsed * 0.15;
    torus2.rotation.z = elapsed * 0.1;

    // Sphere
    sphere.rotation.x = elapsed * 0.1;
    sphere.rotation.y = elapsed * 0.15;
    sphere.position.y = -10 + Math.sin(elapsed * 0.4) * 3;

    // Camera subtle sway
    camera.position.x = targetMouse.x * 2;
    camera.position.y = -targetMouse.y * 2;
    camera.lookAt(scene.position);

    renderer.render(scene, camera);
  }

  animate();
}

// ============================================
// THEME TOGGLE
// ============================================
function initTheme() {
  const root      = document.documentElement;
  const toggleBtn = document.getElementById('theme-toggle');

  // Inject glow div once
  let glow = document.querySelector('.theme-glow');
  if (!glow) {
    glow = document.createElement('div');
    glow.className = 'theme-glow';
    document.body.prepend(glow);
  }

  // Initial theme: saved > OS preference > dark
  const saved       = localStorage.getItem('theme');
  const prefersLight = window.matchMedia('(prefers-color-scheme: light)').matches;
  root.setAttribute('data-theme', saved || (prefersLight ? 'light' : 'dark'));

  toggleBtn.addEventListener('click', () => {
    const next    = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    root.setAttribute('data-theme', next);
    localStorage.setItem('theme', next);

    if (next === 'dark' && !reduced) {
      glow.classList.remove('flare');
      void glow.offsetWidth;        // force reflow so animation replays
      glow.classList.add('flare');
    }
  });
}

// ============================================
// LOADER
// ============================================
function initLoader() {
  const loader = document.getElementById('loader');
  window.addEventListener('load', () => {
    setTimeout(() => {
      loader.classList.add('hidden');
    }, 1800);
  });
}

// ============================================
// NAVBAR
// ============================================
function initNavbar() {
  const navbar = document.getElementById('navbar');
  const mobileToggle = document.getElementById('mobile-toggle');
  const mobileMenu = document.getElementById('mobile-menu');
  const navCta = document.getElementById('nav-cta');
  const navLinks = document.querySelectorAll('.nav-link');
  const mobileLinks = document.querySelectorAll('.mobile-link');
  const headerOffset = 70;

  function scrollToSection(selector) {
    const el = document.querySelector(selector);
    if (el) {
      const elementPosition = el.getBoundingClientRect().top;
      const offsetPosition = elementPosition + window.pageYOffset - headerOffset;
      window.scrollTo({
        top: offsetPosition,
        behavior: 'smooth'
      });
    }
  }

  // Scroll effect
  window.addEventListener('scroll', () => {
    if (window.scrollY > 50) {
      navbar.classList.add('scrolled');
    } else {
      navbar.classList.remove('scrolled');
    }

    // Active section tracking
    const sections = ['hero', 'about', 'upload', 'results'];
    for (const id of sections) {
      const section = document.getElementById(id);
      if (section) {
        const rect = section.getBoundingClientRect();
        if (rect.top <= 200 && rect.bottom >= 200) {
          navLinks.forEach(l => l.classList.remove('active'));
          const activeLink = document.querySelector(`.nav-link[data-section="${id}"]`);
          if (activeLink) activeLink.classList.add('active');
        }
      }
    }
  });

  // Mobile menu
  mobileToggle.addEventListener('click', () => {
    mobileToggle.classList.toggle('active');
    mobileMenu.classList.toggle('open');
  });

  // Smooth scroll links
  navLinks.forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const target = link.getAttribute('href');
      scrollToSection(target);
    });
  });

  mobileLinks.forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const target = link.getAttribute('href');
      mobileToggle.classList.remove('active');
      mobileMenu.classList.remove('open');
      scrollToSection(target);
    });
  });

  // CTA scroll
  navCta.addEventListener('click', () => {
    scrollToSection('#upload');
  });

  // Mobile CTA
  document.querySelectorAll('.mobile-cta').forEach(btn => {
    btn.addEventListener('click', () => {
      mobileToggle.classList.remove('active');
      mobileMenu.classList.remove('open');
      scrollToSection('#upload');
    });
  });
}

// ============================================
// STAT COUNTER ANIMATION
// ============================================
function initStatCounters() {
  const stats = document.querySelectorAll('.stat-number');
  let animated = false;

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting && !animated) {
        animated = true;
        stats.forEach(stat => {
          const targetStr = stat.dataset.target;
          const target = parseFloat(targetStr);
          const decimals = targetStr.includes('.') ? targetStr.split('.')[1].length : 0;
          const duration = 2000;
          const startTime = performance.now();

          function updateCounter(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = eased * target;

            stat.textContent = decimals > 0 ? current.toFixed(decimals) : Math.floor(current).toLocaleString();

            if (progress < 1) {
              requestAnimationFrame(updateCounter);
            }
          }

          requestAnimationFrame(updateCounter);
        });
      }
    });
  }, { threshold: 0.1 });

  const heroStats = document.getElementById('hero-stats');
  if (heroStats) {
    const loader = document.getElementById('loader');
    
    const startObserving = () => {
      observer.observe(heroStats);
    };

    if (loader && !loader.classList.contains('hidden')) {
      const checkLoader = setInterval(() => {
        if (loader.classList.contains('hidden')) {
          clearInterval(checkLoader);
          startObserving();
        }
      }, 100);
      
      // Fallback
      setTimeout(() => {
        clearInterval(checkLoader);
        startObserving();
      }, 2500);
    } else {
      startObserving();
    }
  }
}

// ============================================
// INTERSECTION OBSERVERS (Scroll animations)
// ============================================
function initScrollAnimations() {
  // Feature cards
  const featureCards = document.querySelectorAll('.feature-card');
  const cardObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry, index) => {
      if (entry.isIntersecting) {
        setTimeout(() => {
          entry.target.classList.add('visible');
        }, index * 100);
        cardObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.2 });

  featureCards.forEach(card => cardObserver.observe(card));

  // Timeline items
  const timelineItems = document.querySelectorAll('.timeline-item');
  const timelineObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add('visible');
        timelineObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.3 });

  timelineItems.forEach(item => timelineObserver.observe(item));
}

// ============================================
// FILE UPLOAD
// ============================================
const ALLOWED_TYPES  = ['image/jpeg', 'image/png', 'image/jpg', 'application/dicom'];
const MAX_SIZE_BYTES = 10 * 1024 * 1024;
let _lastUploadedBase64 = null;

function initUpload() {
  const uploadZone  = document.getElementById('upload-zone');
  const fileInput   = document.getElementById('file-input');
  const previewZone = document.getElementById('preview-zone');
  const previewImage = document.getElementById('preview-image');
  const fileName    = document.getElementById('file-name');
  const fileSize    = document.getElementById('file-size');
  const removeFile  = document.getElementById('remove-file');
  const nextStep1   = document.getElementById('next-step-1');

  let uploadedFile = null;

  uploadZone.addEventListener('click', () => fileInput.click());

  uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('dragover');
  });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
  uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  function showUploadError(msg) {
    let errEl = document.getElementById('upload-error');
    if (!errEl) {
      errEl = document.createElement('div');
      errEl.id = 'upload-error';
      errEl.className = 'upload-error-card';
      uploadZone.parentNode.insertBefore(errEl, uploadZone.nextSibling);
    }
    errEl.innerHTML = `<span class="upload-error-icon">&#9888;</span><div><strong>Invalid File</strong><p>${msg}</p></div>`;
    errEl.style.display = 'flex';
    uploadZone.classList.add('upload-zone-invalid');
    uploadZone.classList.remove('upload-zone-valid');
    nextStep1.disabled = true;
    uploadedFile = null;
  }

  function clearUploadError() {
    const errEl = document.getElementById('upload-error');
    if (errEl) errEl.style.display = 'none';
    uploadZone.classList.remove('upload-zone-invalid');
  }

  function setValidState(file, previewUrl) {
    uploadedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => { _lastUploadedBase64 = e.target.result.split(',')[1]; };
    reader.readAsDataURL(file);
    if (previewUrl) {
      previewImage.src = previewUrl;
    }
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);
    uploadZone.style.display = 'none';
    previewZone.classList.remove('hidden');
    nextStep1.disabled = false;
    uploadZone.classList.add('upload-zone-valid');
    clearUploadError();
  }

  function validateRetinaWithProgress(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE_URL}/validate-retina`);
      
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          const percent = Math.round((e.loaded / e.total) * 100);
          onProgress(percent);
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const data = JSON.parse(xhr.responseText);
            if (data.valid) {
              resolve(null);
            } else {
              const conf = data.confidence != null ? ` (confidence: ${(data.confidence * 100).toFixed(1)}%)` : '';
              resolve(data.message || `This does not appear to be a retinal fundus image${conf}. Please upload a fundus camera photograph.`);
            }
          } catch {
            reject(new Error('Invalid response from validation service.'));
          }
        } else {
          try {
            const data = JSON.parse(xhr.responseText);
            resolve(data.message || `Validation failed with status ${xhr.status}`);
          } catch {
            reject(new Error(`Server returned error status ${xhr.status}`));
          }
        }
      };

      xhr.onerror = () => reject(new Error('Network error. Unable to connect to validation service.'));
      
      const formData = new FormData();
      formData.append('image', file);
      xhr.send(formData);
    });
  }

  async function handleFile(file) {
    clearUploadError();
    nextStep1.disabled = true;

    const extension = file.name.split('.').pop().toLowerCase();
    const isDICOM = extension === 'dcm' || extension === 'dicom' || file.type === 'application/dicom';
    
    // Client-side checks: file type and size
    if (!ALLOWED_TYPES.includes(file.type) && !isDICOM) {
      showUploadError('Invalid file type. Please upload a JPG, PNG, or DICOM image.');
      return;
    }
    if (file.size > MAX_SIZE_BYTES) {
      showUploadError('File is too large. Maximum size is 10MB.');
      return;
    }

    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);

    uploadZone.querySelector('h3').textContent = 'Validating retinal image...';
    
    let progressContainer = document.getElementById('upload-progress-container');
    if (!progressContainer) {
      progressContainer = document.createElement('div');
      progressContainer.id = 'upload-progress-container';
      progressContainer.className = 'progress-bar';
      progressContainer.style.marginTop = '16px';
      progressContainer.style.maxWidth = '300px';
      progressContainer.innerHTML = '<div class="progress-fill" id="upload-progress-fill" style="width: 0%"></div>';
      uploadZone.appendChild(progressContainer);
    }
    progressContainer.style.display = 'block';
    const progressFill = document.getElementById('upload-progress-fill');
    progressFill.style.width = '0%';

    try {
      const validationError = await validateRetinaWithProgress(file, (percent) => {
        progressFill.style.width = percent + '%';
        uploadZone.querySelector('h3').textContent = `Uploading/Validating... ${percent}%`;
      });
      
      progressContainer.style.display = 'none';
      uploadZone.querySelector('h3').textContent = 'Drop Retinal Fundus Image Here';

      if (validationError) {
        showUploadError(validationError);
        return;
      }

      let previewUrl = '';
      if (isDICOM) {
        previewImage.style.display = 'none';
        let dicomPreview = document.getElementById('dicom-preview-icon');
        if (!dicomPreview) {
          dicomPreview = document.createElement('div');
          dicomPreview.id = 'dicom-preview-icon';
          dicomPreview.style.width = '100%';
          dicomPreview.style.height = '100%';
          dicomPreview.style.display = 'flex';
          dicomPreview.style.flexDirection = 'column';
          dicomPreview.style.alignItems = 'center';
          dicomPreview.style.justifyContent = 'center';
          dicomPreview.style.background = 'rgba(255,255,255,0.02)';
          dicomPreview.style.color = 'var(--accent-cyan)';
          dicomPreview.innerHTML = `
            <svg viewBox="0 0 24 24" width="48" height="48" fill="none" stroke="currentColor" stroke-width="1.5">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
              <polyline points="14 2 14 8 20 8"/>
            </svg>
            <span style="font-size: 0.8rem; margin-top: 8px; color: var(--text-secondary);">DICOM File</span>
          `;
          previewImage.parentNode.insertBefore(dicomPreview, previewImage);
        }
        dicomPreview.style.display = 'flex';
      } else {
        previewImage.style.display = 'block';
        const dicomPreview = document.getElementById('dicom-preview-icon');
        if (dicomPreview) dicomPreview.style.display = 'none';
        previewUrl = URL.createObjectURL(file);
      }
      setValidState(file, previewUrl);
    } catch (err) {
      progressContainer.style.display = 'none';
      uploadZone.querySelector('h3').textContent = 'Drop Retinal Fundus Image Here';
      showUploadError(err.message || 'Validation failed due to network error.');
    }
  }

  function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024, sizes = ['Bytes', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  }

  removeFile.addEventListener('click', () => {
    uploadedFile = null;
    fileInput.value = '';
    previewImage.src = '';
    previewImage.style.display = 'block';
    const dicomPreview = document.getElementById('dicom-preview-icon');
    if (dicomPreview) dicomPreview.style.display = 'none';
    uploadZone.style.display = 'flex';
    previewZone.classList.add('hidden');
    nextStep1.disabled = true;
    clearUploadError();
  });

  return { getFile: () => uploadedFile };
}

// ============================================
// MULTI-STEP FORM
// ============================================
function initFormSteps() {
  const steps = document.querySelectorAll('.step');
  const stepLines = document.querySelectorAll('.step-line');
  const formSteps = document.querySelectorAll('.form-step');
  const nextStep1 = document.getElementById('next-step-1');
  const prevStep2 = document.getElementById('prev-step-2');
  const submitBtn = document.getElementById('submit-analysis');
  const patientForm = document.getElementById('patient-form');

  function goToStep(stepNum) {
    formSteps.forEach(s => s.classList.remove('active'));
    steps.forEach((s, i) => {
      s.classList.remove('active', 'completed');
      if (i + 1 < stepNum) s.classList.add('completed');
      if (i + 1 === stepNum) s.classList.add('active');
    });
    stepLines.forEach((line, i) => {
      if (i + 1 < stepNum) {
        line.classList.add('filled');
      } else {
        line.classList.remove('filled');
      }
    });
    document.getElementById(`step-${stepNum}`).classList.add('active');
  }

  nextStep1.addEventListener('click', () => goToStep(2));
  prevStep2.addEventListener('click', () => goToStep(1));

  patientForm.addEventListener('submit', (e) => {
    e.preventDefault();
    goToStep(3);
    runAnalysis();
  });
}

// ============================================
// ANALYSIS WORKFLOW
// ============================================
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8001').replace(/\/$/, '');

function buildPatientPayload() {
  return {
    age:          parseInt(document.getElementById('patient-age').value, 10)    || 55,
    gender:       parseInt(document.getElementById('patient-gender').value, 10) || 1,
    height:       parseFloat(document.getElementById('patient-height').value)   || 170,
    weight:       parseFloat(document.getElementById('patient-weight').value)   || 70,
    systolic_bp:  parseInt(document.getElementById('bp-systolic').value, 10)    || 120,
    diastolic_bp: parseInt(document.getElementById('bp-diastolic').value, 10)   || 80,
    cholesterol:  parseInt(document.getElementById('cholesterol').value, 10)    || 1,
    glucose:      parseInt(document.getElementById('glucose').value, 10)        || 1,
    smoking:      parseInt(document.getElementById('smoke').value, 10)          || 0,
    alcohol:      parseInt(document.getElementById('alcohol').value, 10)        || 0,
    active:       parseInt(document.getElementById('active').value, 10)         || 0,
  };
}

async function runAnalysis() {
  const progressFill = document.getElementById('progress-fill');
  const analyzingStatus = document.getElementById('analyzing-status');
  const analyzingDetail = document.getElementById('analyzing-detail');
  const resultsSection = document.getElementById('results');
  const fileInput = document.getElementById('file-input');
  const uploadedFile = fileInput.files[0];

  // Reset Results conditionality
  const resultsPlaceholder = document.getElementById('results-placeholder');
  const resultsContent = document.getElementById('results-content');
  if (resultsPlaceholder) resultsPlaceholder.classList.remove('hidden');
  if (resultsContent) resultsContent.classList.add('hidden');

  // Reset Error/Analyzing views in Step 3
  const errorView = document.getElementById('analysis-error-view');
  const analyzingView = document.getElementById('analyzing-view');
  if (errorView) errorView.classList.add('hidden');
  if (analyzingView) analyzingView.classList.remove('hidden');

  if (!uploadedFile) {
    analyzingStatus.textContent = 'No image selected';
    analyzingDetail.textContent = 'Please upload a retinal fundus image before analyzing.';
    return;
  }

  // Pre-load parameters
  const p = buildPatientPayload();
  const formData = new FormData();
  formData.append('image',        uploadedFile);
  formData.append('age',          p.age);
  formData.append('gender',       p.gender);
  formData.append('height',       p.height);
  formData.append('weight',       p.weight);
  formData.append('systolic_bp',  p.systolic_bp);
  formData.append('diastolic_bp', p.diastolic_bp);
  formData.append('cholesterol',  p.cholesterol);
  formData.append('glucose',      p.glucose);
  formData.append('smoking',      p.smoking);
  formData.append('alcohol',      p.alcohol);
  formData.append('active',       p.active);

  // Trigger parallel API request
  let apiPromise = fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    body: formData,
  });

  // Track min-duration animation over 3.5 seconds
  const minDuration = 3500;
  const startTime = performance.now();
  let apiData = null;
  let apiError = null;

  apiPromise
    .then(async (res) => {
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        const detail = errorData.detail;
        if (detail && typeof detail === 'object' && detail.stage === 'retina_validation') {
          const conf = detail.confidence != null ? ` (confidence: ${(detail.confidence * 100).toFixed(1)}%)` : '';
          throw new Error(`Not a retinal image${conf}. ${detail.message}`);
        }
        throw new Error((typeof detail === 'string' ? detail : null) || 'Prediction request failed');
      }
      return res.json();
    })
    .then((data) => {
      apiData = data;
    })
    .catch((err) => {
      apiError = err;
    });

  const stages = [
    { maxProgress: 25, status: 'Analyzing Retinal Image…', detail: 'Preprocessing fundus image…' },
    { maxProgress: 50, status: 'Analyzing Retinal Image…', detail: 'Extracting vascular features…' },
    { maxProgress: 75, status: 'Running Neural Network…', detail: 'Running neural network…' },
    { maxProgress: 90, status: 'Computing Risk Score…', detail: 'Generating risk report…' }
  ];

  function updateLoop(now) {
    const elapsed = now - startTime;
    const timeRatio = Math.min(elapsed / minDuration, 1);
    const targetProgress = timeRatio * 90;
    
    let currentStep = stages[stages.length - 1];
    for (let i = 0; i < stages.length; i++) {
      if (targetProgress <= stages[i].maxProgress) {
        currentStep = stages[i];
        break;
      }
    }

    progressFill.style.width = targetProgress + '%';
    analyzingStatus.textContent = currentStep.status;
    analyzingDetail.textContent = currentStep.detail;

    if (timeRatio < 1) {
      requestAnimationFrame(updateLoop);
    } else {
      waitForAPI();
    }
  }

  requestAnimationFrame(updateLoop);

  function waitForAPI() {
    if (apiError) {
      handleAnalysisError(apiError);
    } else if (apiData) {
      completeAnalysis(apiData);
    } else {
      progressFill.style.width = '90%';
      analyzingStatus.textContent = 'Computing Risk Score…';
      analyzingDetail.textContent = 'Awaiting final clinical features from server…';
      setTimeout(waitForAPI, 100);
    }
  }

  function completeAnalysis(prediction) {
    progressFill.style.width = '100%';
    analyzingStatus.textContent = 'Analysis Complete!';
    analyzingDetail.textContent = 'Finalizing risk assessment…';

    setTimeout(() => {
      if (resultsPlaceholder) resultsPlaceholder.classList.add('hidden');
      if (resultsContent) resultsContent.classList.remove('hidden');
      
      const headerOffset = 70;
      if (resultsSection) {
        const elementPosition = resultsSection.getBoundingClientRect().top;
        const offsetPosition = elementPosition + window.pageYOffset - headerOffset;
        window.scrollTo({ top: offsetPosition, behavior: 'smooth' });
      }

      populateResults(prediction);
      initReportSection(prediction, uploadedFile);
    }, 600);
  }

  function handleAnalysisError(error) {
    console.error(error);
    if (analyzingView) analyzingView.classList.add('hidden');
    if (errorView) {
      errorView.classList.remove('hidden');
      const errTitle = document.getElementById('error-title');
      const errMsg = document.getElementById('error-message');
      const retryBtn = document.getElementById('error-retry-btn');

      const msg = error.message || '';
      if (msg.includes('Not a retinal image') || msg.includes('retina_validation') || msg.includes('quality')) {
        errTitle.textContent = 'Image Quality Verification Failed';
        errMsg.textContent = 'The uploaded file failed retina quality validation. Please ensure it is a clear, non-blurry retinal fundus camera photo.';
        retryBtn.textContent = 'Upload Different Image';
        retryBtn.onclick = () => {
          document.getElementById('remove-file').click();
          const steps = document.querySelectorAll('.step');
          const formSteps = document.querySelectorAll('.form-step');
          formSteps.forEach(s => s.classList.remove('active'));
          steps.forEach(s => s.classList.remove('active', 'completed'));
          steps[0].classList.add('active');
          document.getElementById('step-1').classList.add('active');
        };
      } else if (msg.includes('Failed to fetch') || msg.includes('NetworkError') || msg.includes('connect')) {
        errTitle.textContent = 'Service Temporarily Unavailable';
        errMsg.textContent = 'Could not connect to the medical AI prediction server. The service might be offline or undergoing maintenance.';
        retryBtn.textContent = 'Retry Prediction';
        retryBtn.onclick = () => {
          runAnalysis();
        };
      } else {
        errTitle.textContent = 'Server Inference Error';
        errMsg.textContent = `The AI model server returned an error: ${msg}. Please check the input parameters and retry.`;
        retryBtn.textContent = 'Retry Prediction';
        retryBtn.onclick = () => {
          runAnalysis();
        };
      }
    }
  }
}

// ============================================
// POPULATE RESULTS
// ============================================
function populateResults(prediction, errorMessage) {
  const gaugeNumber = document.getElementById('gauge-number');
  const gaugeArc = document.getElementById('gauge-arc');
  const riskLevelEl = document.getElementById('risk-level');
  const riskDescEl = document.getElementById('risk-description');
  const totalArc = 251.2;

  const riskScore = prediction?.combined?.confidence != null ? Math.round(prediction.combined.confidence) : null;
  const targetDash = riskScore != null ? (riskScore / 100) * totalArc : 0;

  if (riskScore == null) {
    gaugeNumber.textContent = '-';
    gaugeArc.setAttribute('stroke-dasharray', `0 ${totalArc}`);
  }

  const startTime = performance.now();
  const duration = 2000;

  function animateGauge(now) {
    const elapsed = now - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);

    if (riskScore != null) {
      const currentVal = Math.floor(eased * riskScore);
      gaugeNumber.textContent = currentVal;
      gaugeArc.setAttribute('stroke-dasharray', `${eased * targetDash} ${totalArc}`);
    }

    if (progress < 1 && riskScore != null) {
      requestAnimationFrame(animateGauge);
    }
  }

  if (riskScore != null) {
    requestAnimationFrame(animateGauge);
  }

  let level;
  let desc;

  if (errorMessage || !prediction?.combined) {
    level = '<span class="risk-badge moderate">No Results</span>';
    desc = errorMessage
      ? `The backend could not complete the prediction: ${errorMessage}`
      : 'No backend prediction is available. Please ensure the backend is running and try again.';
    riskLevelEl.innerHTML = level;
    riskDescEl.textContent = desc;
  } else if (prediction.combined.risk === 'High') {
    level = '<span class="risk-badge high">High Risk</span>';
    desc = 'The combined image and biometrics analysis indicates elevated cardiovascular risk. We strongly recommend consulting a cardiologist for further diagnostic testing.';
    riskLevelEl.innerHTML = level;
    riskDescEl.textContent = desc;
  } else if (prediction.combined.risk === 'Medium') {
    level = '<span class="risk-badge moderate">Moderate Risk</span>';
    desc = 'The analysis indicates moderate cardiovascular risk. A follow-up with a healthcare professional is recommended.';
    riskLevelEl.innerHTML = level;
    riskDescEl.textContent = desc;
  } else {
    level = '<span class="risk-badge low">Low Risk</span>';
    desc = 'Great news! The analysis indicates a low cardiovascular risk. Continue maintaining a healthy lifestyle with regular exercise and balanced nutrition.';
    riskLevelEl.innerHTML = level;
    riskDescEl.textContent = desc;
  }

  const vesselTortuosity = prediction?.image_model?.confidence ?? null;
  const avRatio = prediction?.tabular_model?.confidence ?? null;
  const opticDisc = prediction?.image_model?.probabilities?.High ?? null;
  const hemorrhage = prediction?.combined?.confidence ?? null;

  setTimeout(() => {
    document.getElementById('vessel-tortuosity').style.width = vesselTortuosity != null ? vesselTortuosity + '%' : '0%';
    document.getElementById('vessel-tortuosity-val').textContent = vesselTortuosity != null ? `${vesselTortuosity.toFixed(0)}%` : '-';
    document.getElementById('av-ratio').style.width = avRatio != null ? avRatio + '%' : '0%';
    document.getElementById('av-ratio-val').textContent = avRatio != null ? `${avRatio.toFixed(0)}%` : '-';
    document.getElementById('optic-disc').style.width = opticDisc != null ? opticDisc + '%' : '0%';
    document.getElementById('optic-disc-val').textContent = opticDisc != null ? `${opticDisc.toFixed(0)}%` : '-';
    document.getElementById('hemorrhage').style.width = hemorrhage != null ? hemorrhage + '%' : '0%';
    document.getElementById('hemorrhage-val').textContent = hemorrhage != null ? `${hemorrhage.toFixed(0)}%` : '-';
  }, 500);

  // Risk factors
  const age         = parseInt(document.getElementById('patient-age').value, 10)    || 55;
  const bpSys       = parseInt(document.getElementById('bp-systolic').value, 10)    || 120;
  const bpDia       = parseInt(document.getElementById('bp-diastolic').value, 10)   || 80;
  const cholesterol = parseInt(document.getElementById('cholesterol').value, 10)    || 1;
  const glucose     = parseInt(document.getElementById('glucose').value, 10)        || 1;
  const smoking     = parseInt(document.getElementById('smoke').value, 10)          || 0;
  const alcohol     = parseInt(document.getElementById('alcohol').value, 10)        || 0;
  const active      = parseInt(document.getElementById('active').value, 10)         || 0;
  const cholLabels  = { 1: 'Normal', 2: 'Above normal', 3: 'Well above normal' };
  const glucLabels  = { 1: 'Normal', 2: 'Above normal', 3: 'Well above normal' };

  const factorList = document.getElementById('factor-list');
  const factors = [
    { label: 'Age',           value: `${age} years`,              risk: age > 50 },
    { label: 'Blood Pressure',value: `${bpSys}/${bpDia} mmHg`,   risk: bpSys > 130 || bpDia > 85 },
    { label: 'Cholesterol',   value: cholLabels[cholesterol],     risk: cholesterol > 1 },
    { label: 'Glucose',       value: glucLabels[glucose],         risk: glucose > 1 },
    { label: 'Smoking',       value: smoking ? 'Yes' : 'No',      risk: smoking === 1 },
    { label: 'Alcohol',       value: alcohol ? 'Yes' : 'No',      risk: alcohol === 1 },
    { label: 'Active',        value: active ? 'Yes' : 'No',       risk: active === 0 },
  ];

  factorList.innerHTML = factors.map(f => `
    <div class="factor-item">
      <span class="factor-label">${f.label}</span>
      <span class="factor-value ${f.risk ? 'risk-positive' : 'risk-negative'}">${f.value}</span>
    </div>
  `).join('');
}

// ============================================
// REPORT SECTION
// ============================================
let _lastPrediction  = null;
let _lastUploadedURL = null;

function initReportSection(prediction, uploadedFile) {
  const section = document.getElementById('report-section');
  section.style.display = 'block';

  _lastPrediction  = prediction;
  _lastUploadedURL = uploadedFile ? URL.createObjectURL(uploadedFile) : null;

  const origImg    = document.getElementById('gradcam-original');
  const heatmapImg = document.getElementById('gradcam-heatmap');
  const unavail    = document.getElementById('gradcam-unavailable');

  if (_lastUploadedURL) origImg.src = _lastUploadedURL;

  const b64 = prediction?.gradcam_overlay_base64;
  const isValidB64 = typeof b64 === 'string' && b64.trim().length > 0 && b64 !== 'None' && b64 !== 'null';

  if (isValidB64) {
    heatmapImg.src = `data:image/png;base64,${b64}`;
    heatmapImg.style.display = 'block';
    heatmapImg.classList.remove('hidden');
    unavail.style.display = 'none';
    unavail.classList.add('hidden');
  } else {
    heatmapImg.removeAttribute('src');
    heatmapImg.style.display = 'none';
    heatmapImg.classList.add('hidden');
    unavail.style.display = 'block';
    unavail.classList.remove('hidden');
  }

  _fetchReportLayers(prediction);
}

async function _fetchReportLayers(prediction) {
  const p = buildPatientPayload();
  const riskLevel = prediction?.combined?.risk || 'Low';

  const shapEl = document.getElementById('shap-content');
  const diagEl = document.getElementById('diagnosis-content');
  const summaryEl  = document.getElementById('summary-content');

  // Reset loading states and contents
  shapEl.classList.add('report-loading');
  shapEl.innerHTML = 'Computing feature contributions…';
  diagEl.classList.add('report-loading');
  diagEl.innerHTML = 'Generating clinical diagnosis…';
  summaryEl.classList.add('report-loading');
  summaryEl.innerHTML = 'Generating summary…';

  const [explainData, diagnosisData] = await Promise.allSettled([
    fetch(`${API_BASE_URL}/api/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ inputs: p, risk_level: riskLevel, risk_prob: prediction?.combined?.confidence ?? 0 }),
    }).then(r => r.json()),

    fetch(`${API_BASE_URL}/api/diagnosis`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        inputs:             p,
        risk_level:         riskLevel,
        image_confidence:   prediction?.image_model?.confidence   ?? 0,
        tabular_confidence: prediction?.tabular_model?.confidence ?? 0,
        layer1:             null,
      }),
    }).then(r => r.json()),
  ]);

  const explain   = explainData.status   === 'fulfilled' ? explainData.value   : null;
  const diagResp  = diagnosisData.status === 'fulfilled' ? diagnosisData.value : null;

  shapEl.classList.remove('report-loading');
  const shap   = explain?.layer2_shap;
  if (shap?.chart_base64) {
    shapEl.innerHTML = `
      <img class="shap-chart" src="data:image/png;base64,${shap.chart_base64}" alt="SHAP feature contribution chart" />
      <p class="report-caption">Red bars increase CVD risk; green bars decrease it. Values are SHAP contributions from the tabular model.</p>
    `;
  } else {
    shapEl.innerHTML = '<p class="report-unavail">Feature contribution chart unavailable.</p>';
  }

  diagEl.classList.remove('report-loading');
  const diagText = diagResp?.diagnosis;
  if (diagText) {
    diagEl.innerHTML = `<div class="report-diagnosis-text">${diagText}</div>`;
  } else {
    const layer1 = explain?.layer1_rules;
    if (layer1) {
      try {
        const r2 = await fetch(`${API_BASE_URL}/api/diagnosis`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            inputs:             p,
            risk_level:         riskLevel,
            image_confidence:   prediction?.image_model?.confidence   ?? 0,
            tabular_confidence: prediction?.tabular_model?.confidence ?? 0,
            layer1,
          }),
        });
        const d2 = await r2.json();
        diagEl.innerHTML = d2.diagnosis
          ? `<div class="report-diagnosis-text">${d2.diagnosis}</div>`
          : '<p class="report-unavail">Diagnosis unavailable.</p>';
      } catch {
        diagEl.innerHTML = '<p class="report-unavail">Diagnosis unavailable.</p>';
      }
    } else {
      diagEl.innerHTML = '<p class="report-unavail">Diagnosis unavailable.</p>';
    }
  }

  summaryEl.classList.remove('report-loading');
  const layer1     = explain?.layer1_rules;
  const biogpt     = explain?.layer3_biogpt_summary;
  const diagFinal  = diagEl.querySelector('.report-diagnosis-text')?.textContent || diagEl.textContent || '';

  summaryEl.innerHTML = _buildSummaryHTML({
    riskLevel,
    prediction,
    layer1,
    biogpt,
    diagnosis: diagFinal,
  });

  _lastExplain   = explain;
  _lastRiskLevel = riskLevel;
}

function _buildSummaryHTML({ riskLevel, prediction, layer1, biogpt, diagnosis }) {
  const imgConf = prediction?.image_model?.confidence?.toFixed(1)  ?? '-';
  const tabConf = prediction?.tabular_model?.confidence?.toFixed(1) ?? '-';
  const fusConf = prediction?.combined?.confidence?.toFixed(1)      ?? '-';

  const riskClass = { High: 'high', Medium: 'moderate', Low: 'low' }[riskLevel] || 'moderate';

  let layer1HTML = '';
  if (layer1) {
    const cols = [
      { title: 'At-Risk Regions',    items: layer1.at_risk_regions   || [] },
      { title: 'Recommended Tests',  items: layer1.recommended_tests || [] },
      { title: 'Lifestyle Advice',   items: layer1.lifestyle_advice  || [] },
    ];
    layer1HTML = `
      <div class="summary-layer1">
        ${cols.map(c => `
          <div>
            <div class="explain-col-title">${c.title}</div>
            <ul>${c.items.map(i => `<li>${i}</li>`).join('')}</ul>
          </div>
        `).join('')}
      </div>
    `;
  }

  const biogptHTML = biogpt
    ? `<div class="summary-biogpt"><p>${biogpt}</p></div>`
    : '';

  return `
    <div class="summary-scores">
      <div class="summary-score-item">
        <span class="summary-score-label">Image Model</span>
        <span class="summary-score-val">${imgConf}%</span>
      </div>
      <div class="summary-score-item">
        <span class="summary-score-label">Ensemble Model (XGB · LGB · MLP · RF)</span>
        <span class="summary-score-val">${tabConf}%</span>
      </div>
      <div class="summary-score-item highlight">
        <span class="summary-score-label">Fused Risk</span>
        <span class="summary-score-val risk-badge ${riskClass}">${riskLevel} &nbsp;${fusConf}%</span>
      </div>
    </div>
    ${layer1HTML}
    ${biogptHTML}
    <p class="explain-disclaimer">${layer1?.disclaimer || 'This output is for research purposes only and is not a substitute for professional medical advice.'}</p>
    <div class="summary-actions">
      <button class="btn btn-primary btn-sm" id="download-pdf-btn">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 0 2 2H5a2 2 0 0 0-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        Download PDF Report
      </button>
    </div>
  `;
}

// ============================================
// RESULT ACTIONS
// ============================================
let _lastExplain   = null;
let _lastRiskLevel = null;

function initResultActions() {
  const newScanBtn = document.getElementById('new-scan');

  const container = document.getElementById('results') || document;
  container.addEventListener('click', async (e) => {
    const btn = e.target.closest('#download-pdf-btn');
    if (!btn) return;

    const modal = document.getElementById('patient-modal');
    const input = document.getElementById('patient-name-input');
    const cancelBtn = document.getElementById('cancel-pdf-btn');
    const confirmBtn = document.getElementById('confirm-pdf-btn');

    if (!modal) return;

    modal.classList.remove('hidden');
    modal.classList.add('show');
    input.value = '';
    setTimeout(() => input.focus(), 50);

    const cleanupModal = () => {
      modal.classList.remove('show');
      modal.classList.add('hidden');
      confirmBtn.onclick = null;
      cancelBtn.onclick = null;
      input.onkeydown = null;
      modal.onclick = null;
    };

    cancelBtn.onclick = () => {
      cleanupModal();
    };

    modal.onclick = (event) => {
      if (event.target === modal) {
        cleanupModal();
      }
    };

    input.onkeydown = (event) => {
      if (event.key === 'Enter') {
        event.preventDefault();
        confirmBtn.click();
      } else if (event.key === 'Escape') {
        cleanupModal();
      }
    };

    confirmBtn.onclick = async () => {
      const patientName = input.value.trim() || 'Unknown Patient';
      cleanupModal();

      btn.disabled = true;
      const originalHTML = btn.innerHTML;
      btn.textContent = 'Generating PDF…';
      try {
        const diagEl = document.getElementById('diagnosis-content');
        const biogptEl = document.querySelector('.summary-biogpt p');
        const clinicalSummaryText = biogptEl ? biogptEl.textContent : (_lastExplain?.layer3_biogpt_summary || '');
        
        const body = {
          patient: {
            name:       patientName,
            id:         `CVD-${Date.now()}`,
            risk_level: _lastRiskLevel || _lastPrediction?.combined?.risk || 'Unknown',
            risk_percentage: _lastPrediction?.combined?.confidence?.toFixed(1) || '0',
          },
          layer1:           _lastExplain?.layer1_rules || {},
          layer3_summary:   diagEl ? diagEl.innerHTML : '',
          clinical_summary: clinicalSummaryText,
          heatmap_base64:   _lastPrediction?.gradcam_overlay_base64 || null,
          retina_base64:    _lastUploadedBase64 || null,
        };
        const res = await fetch(`${API_BASE_URL}/api/report/generate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (!res.ok) throw new Error('PDF generation failed');
        const blob = await res.blob();
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement('a');
        a.href     = url;
        a.download = `CVD_Report_${patientName.replace(/\s+/g, '_')}.pdf`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      } catch (err) {
        alert('PDF download failed: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.innerHTML = originalHTML;
      }
    };
  });

  newScanBtn.addEventListener('click', () => {
    // Reset results placeholder / content
    const resultsPlaceholder = document.getElementById('results-placeholder');
    const resultsContent = document.getElementById('results-content');
    if (resultsPlaceholder) resultsPlaceholder.classList.remove('hidden');
    if (resultsContent) resultsContent.classList.add('hidden');

    document.getElementById('report-section').style.display = 'none';
    const diagnosisSection = document.getElementById('diagnosis-section');
    if (diagnosisSection) diagnosisSection.innerHTML = '';
    document.getElementById('progress-fill').style.width = '0%';
    
    // Clear metrics skeletons
    document.getElementById('vessel-tortuosity').style.width = '0%';
    document.getElementById('vessel-tortuosity-val').innerHTML = '<span class="skeleton-text">Pending...</span>';
    document.getElementById('av-ratio').style.width = '0%';
    document.getElementById('av-ratio-val').innerHTML = '<span class="skeleton-text">Pending...</span>';
    document.getElementById('optic-disc').style.width = '0%';
    document.getElementById('optic-disc-val').innerHTML = '<span class="skeleton-text">Pending...</span>';
    document.getElementById('hemorrhage').style.width = '0%';
    document.getElementById('hemorrhage-val').innerHTML = '<span class="skeleton-text">Pending...</span>';

    document.getElementById('patient-form').reset();

    // Reset file upload
    const uploadZone = document.getElementById('upload-zone');
    const previewZone = document.getElementById('preview-zone');
    uploadZone.style.display = 'flex';
    previewZone.classList.add('hidden');
    document.getElementById('file-input').value = '';
    document.getElementById('next-step-1').disabled = true;

    const dicomPreview = document.getElementById('dicom-preview-icon');
    if (dicomPreview) dicomPreview.style.display = 'none';
    document.getElementById('preview-image').style.display = 'block';

    // Reset error view
    const errorView = document.getElementById('analysis-error-view');
    const analyzingView = document.getElementById('analyzing-view');
    if (errorView) errorView.classList.add('hidden');
    if (analyzingView) analyzingView.classList.remove('hidden');

    // Reset steps
    const steps = document.querySelectorAll('.step');
    const stepLines = document.querySelectorAll('.step-line');
    const formSteps = document.querySelectorAll('.form-step');

    steps.forEach((s, i) => {
      s.classList.remove('active', 'completed');
      if (i === 0) s.classList.add('active');
    });
    stepLines.forEach(l => l.classList.remove('filled'));
    formSteps.forEach(s => s.classList.remove('active'));
    document.getElementById('step-1').classList.add('active');

    // Reset form validation
    const submitBtn = document.getElementById('submit-analysis');
    if (submitBtn) submitBtn.disabled = true;
    document.querySelectorAll('.error-message').forEach(span => {
      span.textContent = '';
      span.classList.remove('visible');
    });
    document.querySelectorAll('.stepper, input, select').forEach(el => {
      el.classList.remove('invalid');
    });

    // Scroll to upload
    const headerOffset = 70;
    const el = document.getElementById('upload');
    if (el) {
      const elementPosition = el.getBoundingClientRect().top;
      const offsetPosition = elementPosition + window.pageYOffset - headerOffset;
      window.scrollTo({ top: offsetPosition, behavior: 'smooth' });
    }
  });
}

// ============================================
// STREAMLIT LAUNCHER
// ============================================
function initStreamlitLauncher() {
  const launchBtn = document.getElementById('open-streamlit-btn');
  if (launchBtn) {
    launchBtn.addEventListener('click', () => {
      window.open('http://localhost:8501', '_blank', 'noopener,noreferrer');
    });
  }
}

// ============================================
// STEPPER BUTTONS
// ============================================
function initSteppers() {
  document.querySelectorAll('.stepper-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const input = document.getElementById(btn.dataset.target);
      const step  = parseFloat(btn.dataset.step) || 1;
      const op    = btn.dataset.op;
      const val   = parseFloat(input.value) || 0;
      input.value = op === '+'
        ? (val + step).toFixed(step % 1 !== 0 ? 2 : 0)
        : Math.max(parseFloat(input.min || 0), val - step).toFixed(step % 1 !== 0 ? 2 : 0);

      // Trigger validation reactively
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
  });
}

// ============================================
// HERO LIVE MONITOR WIDGETS
// ============================================
function initHeroLiveWidgets() {
  const hrEl = document.getElementById('hero-heart-rate');
  const bpEl = document.getElementById('hero-bp');
  const confEl = document.getElementById('hero-confidence');

  if (!hrEl || !bpEl || !confEl) return;

  setInterval(() => {
    const hrVal = Math.floor(Math.random() * (76 - 68 + 1)) + 68;
    hrEl.textContent = `${hrVal} bpm`;

    const sys = Math.floor(Math.random() * (122 - 118 + 1)) + 118;
    const dia = Math.floor(Math.random() * (82 - 78 + 1)) + 78;
    bpEl.textContent = `${sys}/${dia}`;

    const conf = (Math.random() * (98 - 95) + 95).toFixed(1);
    confEl.textContent = `${conf}%`;
  }, 2000);
}

// ============================================
// FORM VALIDATION
// ============================================
function initFormValidation() {
  const patientForm = document.getElementById('patient-form');
  const submitBtn = document.getElementById('submit-analysis');
  if (!patientForm || !submitBtn) return;

  const inputs = [
    { id: 'patient-age', min: 18, max: 120, name: 'Age' },
    { id: 'patient-height', min: 100, max: 250, name: 'Height' },
    { id: 'patient-weight', min: 20, max: 300, name: 'Weight' },
    { id: 'bp-systolic', min: 70, max: 250, name: 'Systolic BP' },
    { id: 'bp-diastolic', min: 40, max: 150, name: 'Diastolic BP' }
  ];

  function validateField(inputConfig) {
    const input = document.getElementById(inputConfig.id);
    const errorSpan = document.getElementById(`error-${inputConfig.id}`);
    if (!input || !errorSpan) return true;

    const val = parseFloat(input.value);
    let isValid = true;
    let errorMsg = '';

    if (input.value === '') {
      isValid = false;
      errorMsg = `${inputConfig.name} is required.`;
    } else if (isNaN(val)) {
      isValid = false;
      errorMsg = `${inputConfig.name} must be a number.`;
    } else if (val < inputConfig.min || val > inputConfig.max) {
      isValid = false;
      errorMsg = `${inputConfig.name} must be between ${inputConfig.min} and ${inputConfig.max}.`;
    }

    const stepperDiv = input.closest('.stepper') || input;

    if (!isValid) {
      stepperDiv.classList.add('invalid');
      input.classList.add('invalid');
      errorSpan.textContent = errorMsg;
      errorSpan.classList.add('visible');
    } else {
      stepperDiv.classList.remove('invalid');
      input.classList.remove('invalid');
      errorSpan.textContent = '';
      errorSpan.classList.remove('visible');
    }

    return isValid;
  }

  function checkFormValidity() {
    let formIsValid = true;
    inputs.forEach(cfg => {
      const ok = validateField(cfg);
      if (!ok) formIsValid = false;
    });

    submitBtn.disabled = !formIsValid;
    return formIsValid;
  }

  inputs.forEach(cfg => {
    const input = document.getElementById(cfg.id);
    if (input) {
      ['input', 'change', 'blur'].forEach(evt => {
        input.addEventListener(evt, () => {
          validateField(cfg);
          
          let allOk = true;
          inputs.forEach(c => {
            const val = parseFloat(document.getElementById(c.id).value);
            if (document.getElementById(c.id).value === '' || isNaN(val) || val < c.min || val > c.max) allOk = false;
          });
          submitBtn.disabled = !allOk;
        });
      });
    }
  });

  checkFormValidity();
}

// ============================================
// INIT ALL
// ============================================
document.addEventListener('DOMContentLoaded', () => {
  initTheme();
  initThreeBackground();
  initLoader();
  initNavbar();
  initStatCounters();
  initScrollAnimations();
  initUpload();
  initFormSteps();
  initSteppers();
  initFormValidation();
  initHeroLiveWidgets();
  initResultActions();
  initStreamlitLauncher();
});
