document.addEventListener("DOMContentLoaded", () => {
    
    // --- Navigation Logic ---
    const navLinks = document.querySelectorAll('.nav-links li');
    const sections = document.querySelectorAll('.page-section');

    navLinks.forEach(link => {
        link.addEventListener('click', () => {
            // Update active link
            navLinks.forEach(item => item.classList.remove('active'));
            link.classList.add('active');

            // Show target section
            const targetId = link.getAttribute('data-target');
            sections.forEach(section => {
                section.classList.remove('active');
                if (section.id === targetId) {
                    section.classList.add('active');
                }
            });
        });
    });

    // --- Fetch initial stats ---
    fetch('/api/stats')
        .then(response => response.json())
        .then(data => {
            // Populate Home Stats
            document.getElementById('home-samples').textContent = data.dataset_size;
            
            let bestAcc = 0;
            let bestModel = '';
            for (const [model, metrics] of Object.entries(data.metrics)) {
                if (metrics.Accuracy > bestAcc) {
                    bestAcc = metrics.Accuracy;
                    bestModel = model;
                }
            }
            document.getElementById('home-accuracy').textContent = (bestAcc * 100).toFixed(0) + '%';
            
            // Populate Metrics Table
            populateMetricsTable(data.metrics);
            
            // Render Charts
            renderMetricsChart(data.metrics);
            renderFeatureImportanceChart(data.feature_importances);
            renderDistributionChart(data.class_distribution);
        })
        .catch(err => console.error("Error fetching stats:", err));

    // --- Prediction Logic ---
    const predictForm = document.getElementById('prediction-form');
    predictForm.addEventListener('submit', (e) => {
        e.preventDefault();
        
        const analyzeBtn = document.getElementById('analyze-btn');
        analyzeBtn.textContent = "Analyzing...";
        analyzeBtn.disabled = true;

        const bodyData = {
            model: document.getElementById('model_choice').value,
            features: {
                profile_pic: document.getElementById('feat_profile_pic').value,
                nums_in_username: document.getElementById('feat_nums_in_username').value,
                fullname_words: document.getElementById('feat_fullname_words').value,
                name_equals_username: document.getElementById('feat_name_equals_username').value,
                description_length: document.getElementById('feat_description_length').value,
                external_url: document.getElementById('feat_external_url').value,
                private: document.getElementById('feat_private').value,
                num_posts: document.getElementById('feat_num_posts').value,
                num_followers: document.getElementById('feat_num_followers').value,
                num_following: document.getElementById('feat_num_following').value
            }
        };

        fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(bodyData)
        })
        .then(res => res.json())
        .then(data => {
            showResult(data, bodyData.model);
            analyzeBtn.textContent = "🚀 Analyze Account";
            analyzeBtn.disabled = false;
        })
        .catch(err => {
            console.error(err);
            analyzeBtn.textContent = "🚀 Analyze Account";
            analyzeBtn.disabled = false;
        });
    });

    function showResult(data, modelChoice) {
        const container = document.getElementById('result-container');
        const badge = document.getElementById('verdict-badge');
        const modelSpan = document.getElementById('res-model');
        const confSpan = document.getElementById('res-confidence');
        const barFill = document.getElementById('res-progress');

        container.classList.remove('hidden');
        
        if (data.prediction === 0) {
            badge.className = 'result-badge badge-real';
            badge.innerHTML = '✅ REAL ACCOUNT';
        } else {
            badge.className = 'result-badge badge-fake';
            badge.innerHTML = '🚨 FAKE ACCOUNT';
        }

        modelSpan.textContent = modelChoice;
        confSpan.textContent = (data.confidence * 100).toFixed(1);
        barFill.style.width = '0%';
        setTimeout(() => {
            barFill.style.width = (data.confidence * 100).toFixed(1) + '%';
        }, 100);
    }

    // --- Visualization Helpers ---
    function populateMetricsTable(metrics) {
        const tbody = document.querySelector('#metrics-table tbody');
        tbody.innerHTML = '';
        
        // Find max values to highlight
        const maxVals = { Accuracy: 0, Precision: 0, Recall: 0, F1: 0 };
        for (const m of Object.values(metrics)) {
            if(m.Accuracy > maxVals.Accuracy) maxVals.Accuracy = m.Accuracy;
            if(m.Precision > maxVals.Precision) maxVals.Precision = m.Precision;
            if(m.Recall > maxVals.Recall) maxVals.Recall = m.Recall;
            if(m["F1 Score"] > maxVals.F1) maxVals.F1 = m["F1 Score"];
        }

        for (const [model, m] of Object.entries(metrics)) {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>${model}</strong></td>
                <td class="${m.Accuracy === maxVals.Accuracy ? 'highlight' : ''}">${m.Accuracy.toFixed(4)}</td>
                <td class="${m.Precision === maxVals.Precision ? 'highlight' : ''}">${m.Precision.toFixed(4)}</td>
                <td class="${m.Recall === maxVals.Recall ? 'highlight' : ''}">${m.Recall.toFixed(4)}</td>
                <td class="${m["F1 Score"] === maxVals.F1 ? 'highlight' : ''}">${m["F1 Score"].toFixed(4)}</td>
            `;
            tbody.appendChild(tr);
        }
    }

    function renderMetricsChart(metrics) {
        const ctx = document.getElementById('metricsChart').getContext('2d');
        const labels = Object.keys(metrics);
        const dataAccuracy = labels.map(l => metrics[l].Accuracy);
        const dataPrecision = labels.map(l => metrics[l].Precision);
        const dataRecall = labels.map(l => metrics[l].Recall);
        const dataF1 = labels.map(l => metrics[l]["F1 Score"]);

        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    { label: 'Accuracy', data: dataAccuracy, backgroundColor: '#667eea' },
                    { label: 'Precision', data: dataPrecision, backgroundColor: '#764ba2' },
                    { label: 'Recall', data: dataRecall, backgroundColor: '#f093fb' },
                    { label: 'F1 Score', data: dataF1, backgroundColor: '#4facfe' }
                ]
            },
            options: {
                responsive: true,
                scales: {
                    y: { beginAtZero: true, max: 1.1 }
                },
                plugins: { legend: { position: 'top' } }
            }
        });
    }

    function renderFeatureImportanceChart(featuresList) {
        const ctx = document.getElementById('featureImportanceChart').getContext('2d');
        
        // Reverse for horizontal bar chart so biggest is at top
        const reversed = [...featuresList].reverse();
        
        const labels = reversed.map(f => f.Feature);
        const data = reversed.map(f => f.Importance);

        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Importance',
                    data: data,
                    backgroundColor: '#10b981',
                    borderRadius: 4
                }]
            },
            options: {
                indexAxis: 'y', // horizontal bar
                responsive: true,
                plugins: { legend: { display: false } }
            }
        });
    }

    function renderDistributionChart(distribution) {
        const ctx = document.getElementById('distributionChart').getContext('2d');
        new Chart(ctx, {
            type: 'pie',
            data: {
                labels: ['Real', 'Fake'],
                datasets: [{
                    data: [distribution.Real, distribution.Fake],
                    backgroundColor: ['#059669', '#dc2626'],
                    borderWidth: 2,
                    borderColor: '#ffffff'
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: { position: 'bottom' }
                }
            }
        });
    }

});
