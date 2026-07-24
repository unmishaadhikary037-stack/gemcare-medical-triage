function sendMessage(){

    let input = document.getElementById("userInput");
    let chatBox = document.getElementById("chatBox");

    let message = input.value;

    if(message === ""){
        return;
    }

    chatBox.innerHTML += `
    <div class="user message">
        ${message}
    </div>
    `;

    fetch("http://127.0.0.1:8000/chat", {
        method: "POST",
        headers:{
            "Content-Type":"application/json"
        },
        body: JSON.stringify({
            message: message
        })
    })

    .then(response => response.json())

    .then(data => {

        chatBox.innerHTML += `
        <div class="bot message">
            ${data.reply}
        </div>
        `;

        chatBox.scrollTop = chatBox.scrollHeight;
    })

    .catch(error => {
        console.log(error);
    });

    input.value="";
}