document.addEventListener("DOMContentLoaded", () => {
async function updateDashboard() {
    try {
        const res = await fetch("/stats");
        const data = await res.json();

        document.getElementById("totalScans").innerText = data.total_scans;
        document.getElementById("pendingResults").innerText = data.pending_results;
        document.getElementById("accuracyRate").innerText = data.accuracy + "%";
    } catch (err) {
        console.error("Failed to update dashboard");
    }
}
    updateDashboard();

    const detectBtn = document.getElementById("detectBtn");
    const btnText = document.getElementById("btnText");
    const loader = document.getElementById("loader");

    detectBtn.addEventListener("click", () => {

        const input = document.createElement("input");
        input.type = "file";
        input.accept = "image/*";

        input.onchange = async () => {

            const file = input.files[0];
            if (!file) return;

            // show loading
            btnText.innerText = "Analyzing...";
            loader.style.display = "inline-block";
            detectBtn.disabled = true;

            const formData = new FormData();
            formData.append("image", file);

            try {
                const response = await fetch("/predict", {
                    method: "POST",
                    body: formData
                });
                    
              if (!response.ok) {
                        throw new Error("Server returned an error");
                 }
                const result = await response.json();

                if (result.error) {
                    alert(result.error);
                } else {

                    document.getElementById("resultBox").style.display = "block";

                    document.getElementById("segImg").src =
                        "data:image/jpeg;base64," + result.segmented;

                    document.getElementById("heatmapImg").src =
                        "data:image/jpeg;base64," + result.gradcam;

                    document.getElementById("diseaseText").innerText = result.disease;

                    document.getElementById("confidenceText").innerText =
                        (result.confidence * 100).toFixed(2) + "%";

                    document.getElementById("attentionText").innerText =
                        ((result.confidence * 100) - 5).toFixed(2) + "%";
                        document.getElementById("chatbotBox").style.display = "block";
                        window.detectedDisease = result.disease;
                }

            } catch (err) {
                 console.error(err);
            }   

            // restore button
            btnText.innerText = "Detect";
            loader.style.display = "none";
            detectBtn.disabled = false;
        };

        input.click();
    });
    // ================= CHATBOT FRONTEND =================
const chatInput = document.getElementById("chatInput");
const sendChat = document.getElementById("sendChat");
const chatMessages = document.getElementById("chatMessages");


if (chatInput && sendChat && chatMessages) {
    sendChat.addEventListener("click", async () => {
      const text = chatInput.value.trim();
      if (!text) return;

      const userDiv = document.createElement("div");
      userDiv.className = "user-msg";
      userDiv.innerText = text;
      chatMessages.appendChild(userDiv);

      chatInput.value = "";

      const botDiv = document.createElement("div");
      botDiv.className = "bot-msg";
      botDiv.innerText = "Analyzing your question...";
      chatMessages.appendChild(botDiv);

      chatMessages.scrollTop = chatMessages.scrollHeight;

      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: text,
            disease: window.detectedDisease || ""
          })
        });

        if (!response.ok) {
          throw new Error("Chat API failed");
        }

        const data = await response.json();
        botDiv.innerText = data.reply;

      } catch (err) {
        console.error(err);
        botDiv.innerText =
          "Sorry, I couldn't answer that right now. Please try again.";
      }

      chatMessages.scrollTop = chatMessages.scrollHeight;
    });
  }


});
