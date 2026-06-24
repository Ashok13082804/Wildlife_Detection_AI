document.addEventListener('DOMContentLoaded', () => {
    // 1. Theme Toggle
    const themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
        themeBtn.addEventListener('click', () => {
            const currentTheme = document.documentElement.getAttribute('data-theme');
            const newTheme = currentTheme === 'light' ? 'dark' : 'light';
            document.documentElement.setAttribute('data-theme', newTheme);
            localStorage.setItem('theme', newTheme);
            themeBtn.innerHTML = newTheme === 'light' ? '<i class="fas fa-moon"></i>' : '<i class="fas fa-sun"></i>';
            
            // Sync theme choice to server if endpoint exists
            fetch('/update_theme', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({theme: newTheme})
            }).catch(e => console.log('Theme sync optional', e));
        });
        
        // Load saved theme
        const savedTheme = localStorage.getItem('theme');
        if (savedTheme) {
            document.documentElement.setAttribute('data-theme', savedTheme);
            themeBtn.innerHTML = savedTheme === 'light' ? '<i class="fas fa-moon"></i>' : '<i class="fas fa-sun"></i>';
        }
    }

    // 2. Drag & Drop Upload
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('image-input');

    if (dropzone && fileInput) {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, () => dropzone.classList.add('dragover'), false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, () => dropzone.classList.remove('dragover'), false);
        });

        dropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                fileInput.files = files;
                handleFiles(files);
            }
        }, false);

        dropzone.addEventListener('click', () => fileInput.click());

        fileInput.addEventListener('change', function() {
            handleFiles(this.files);
        });

        function handleFiles(files) {
            const file = files[0];
            if (file && file.type.startsWith('image/')) {
                const reader = new FileReader();
                reader.onload = (e) => {
                    dropzone.innerHTML = `
                        <img src="${e.target.result}" style="max-height: 200px; border-radius: 12px; margin-bottom: 1rem; box-shadow: 0 4px 15px rgba(0,0,0,0.3);">
                        <p style="font-weight:600; color:var(--primary); font-size: 1.1rem;">${file.name}</p>
                        <p style="font-size: 0.85rem; color: var(--text-secondary); margin-top: 0.5rem;">Click to change image</p>
                    `;
                }
                reader.readAsDataURL(file);
                
                // Show the analyze button with a smooth fade in
                const btn = document.getElementById('analyze-btn');
                if(btn) {
                    btn.style.display = 'inline-flex';
                    btn.classList.add('animate-up');
                }
            }
        }
    }

    // 3. Chatbot System
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const chatMessages = document.getElementById('chat-messages');
    
    if (chatForm && chatInput && chatMessages) {
        const detectionId = chatForm.dataset.detectionId;
        
        chatForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const msg = chatInput.value.trim();
            if (!msg) return;
            
            // Add user message to UI
            addMessage(msg, 'user');
            chatInput.value = '';
            
            // Show typing indicator
            const loadingId = 'loading-' + Date.now();
            addLoadingIndicator(loadingId);
            
            try {
                const res = await fetch(`/api/chat/${detectionId}`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({message: msg})
                });
                const data = await res.json();
                
                // Remove indicator
                const loader = document.getElementById(loadingId);
                if(loader) loader.remove();
                
                // Add AI response
                if (data.response) {
                    addMessage(data.response, 'ai');
                } else {
                    addMessage("Error communicating with the knowledge base.", 'ai');
                }
            } catch (err) {
                const loader = document.getElementById(loadingId);
                if(loader) loader.remove();
                addMessage("Connection failed. Please ensure the server is running offline mode properly.", 'ai');
            }
        });
        
        function addMessage(text, sender) {
            const div = document.createElement('div');
            div.className = `chat-bubble chat-${sender}`;
            
            // Basic markdown parser
            let formattedText = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            formattedText = formattedText.replace(/\*(.*?)\*/g, '<em>$1</em>');
            formattedText = formattedText.replace(/\n/g, '<br>');
            
            div.innerHTML = formattedText;
            chatMessages.appendChild(div);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
        
        function addLoadingIndicator(id) {
            const div = document.createElement('div');
            div.className = `chat-bubble chat-ai`;
            div.id = id;
            div.innerHTML = `
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            `;
            chatMessages.appendChild(div);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
    }
});
