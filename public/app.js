window.addEventListener("DOMContentLoaded", main)

function main() {
  const canvas = document.querySelector("canvas#board")
  const predictButton = document.querySelector("button#predict")
  const clearButton = document.querySelector("button#clear")
  const prediction = document.querySelector("#prediction")

  const context = canvas.getContext("2d");
  clearCanvas()

  let drawing = false;

  canvas.addEventListener("mousedown", () => drawing = true);
  canvas.addEventListener("mouseup", () => drawing = false);
  canvas.addEventListener("mousemove", draw);
  predictButton.addEventListener("click", predict);
  clearButton.addEventListener("click", clearCanvas);

  function draw(event) {
    if (!drawing) return;
    context.fillStyle = "white";
    context.beginPath();
    context.arc(event.offsetX, event.offsetY, 10, 0, Math.PI * 2);
    context.fill();
  }

  function clearCanvas() {
    console.log("Blank canvas")
    context.fillStyle = "black"
    context.clearRect(0, 0, canvas.width, canvas.height);
  }

  async function predict() {
    try {
      console.log("Predicting...")
      const pixels = get28x28Pixels()
      console.log(pixels)
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ pixels })
      })
      if (!response.ok) throw new Error()

      const data = await response.json()
      console.log(data)
      prediction.textContent = data.predictions
    } catch (err) {
      console.log(err)
    }
  }

  function get28x28Pixels() {
    // Downscale to 28x28
    const canvas28 = document.createElement("canvas");
    canvas28.width = 28;
    canvas28.height = 28;
    const context = canvas28.getContext("2d");

    context.drawImage(canvas, 0, 0, 28, 28);

    const imgData = context.getImageData(0, 0, 28, 28).data;
    let pixels = [];

    for (let i = 0; i < imgData.length; i += 4) {
      // grayscale: take red channel (all equal in black/white)
      let grayscale = imgData[i];

      pixels.push(grayscale);
    }

    return pixels; // length 784
  }
}