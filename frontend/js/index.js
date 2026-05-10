let process_btn = document.querySelector('.process-btn');
let clear_btn = document.querySelector('.clear-btn');
let input_img = document.querySelector(".input-img");
let loading = document.querySelector(".loading");
let original_image = document.querySelector(".original-image");
let filter_image = document.querySelector(".filter-image");
let histogramBox = document.querySelector(".histogram");
let get_started = document.querySelector(".get-started");

const filterCards = document.querySelectorAll(".filter-card");

let filterType = null;
let uploadedFileName = null;


// disable initially
if(process_btn && clear_btn){
    process_btn.disabled = true;
    clear_btn.disabled = true;

}
if(loading){

    loading.style.display = "none";
}
// clear Image folder
window.addEventListener("beforeunload", () => {
    navigator.sendBeacon("http://127.0.0.1:8000/clear");
});
if(get_started){

    get_started.addEventListener("click", () => {
        window.location.href="./pages/index.html"
    });
}
    // filter select
filterCards.forEach(card => {
    card.addEventListener("click", () => {

        filterType = card.getAttribute("data-filter");

        filterCards.forEach(item => item.classList.remove("border-gradient"));
        card.classList.add("border-gradient");

        // enable only if image exists
        if (uploadedFileName) {
            process_btn.disabled = false;
        }
    });
});
if(clear_btn){

    clear_btn.addEventListener('click', () => {
        window.location.href = "./index.html"
    })
}


// process click
if(process_btn){

    process_btn.addEventListener("click", () => {
        console.log("BUTTON CLICKED");
        if (!uploadedFileName || !filterType) return;
        console.log(uploadedFileName, filterType);
        
        if (filterType === "edge") {
            detectPlate();
        }
        else{
            applyFilter(filterType)
            
        }
    });
}


// show original image
function showImage(imgPath) {
    original_image.innerHTML = `
        <img class="block h-full object-cover rounded-2xl"
             src="http://127.0.0.1:8000/uploads/${imgPath}" />
        <div class="absolute bg-gray-300 text-black bottom-[2%] left-[5%] rounded-2xl p-3">
            <p>Original</p>
        </div>
    `;
}


// upload image
if(input_img){

    input_img.addEventListener("change", async (e) => {
        
        const file = e.target.files[0];
        
        const formData = new FormData();
        formData.append("image", file);
        
        loading.style.display = "block";
        
        // 1. upload
        const response = await fetch("http://127.0.0.1:8000/upload", {
            method: "POST",
            body: formData
        });
        clear_btn.disabled = false;
        
        const data = await response.json();
        
        if (data.message === "successful") {
            
            uploadedFileName = data.filename;
            showImage(data.filename);
            
            // 2. histogram AFTER upload
            const res = await fetch("http://127.0.0.1:8000/histogram", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    path: `uploads/${data.filename}`
                })
            });
            
            const histData = await res.json();
            
            if (histData.message === "done") {
                histogramBox.innerHTML = `
                <img src="http://127.0.0.1:8000/${histData.path}"
                class="w-full h-auto" />
                `;
            }
        }
        
        loading.style.display = "none";
    }); 
}
    async function applyFilter(filterType) {
        const response = await fetch(`http://127.0.0.1:8000/filter/`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            path: `uploads/${uploadedFileName}`,
            filter_type:filterType
        })
    });

    const data = await response.json();


    if (data.message === "done") {

        filter_image.innerHTML = `
            <img class="block h-full object-cover rounded-2xl"
                 src="http://127.0.0.1:8000/${data.path}" />

            <div class="absolute bg-gray-300 text-black bottom-[2%] left-[5%] rounded-2xl p-3">
                <p>${data.filter_type} filter</p>
            </div>
        `;
    }
}
async function detectPlate() {

    console.log("detectPlate called");

    try {
        const response = await fetch("http://127.0.0.1:8000/detect/", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                path: `uploads/${uploadedFileName}`
            })
        });

        console.log("status:", response.status);

        const data = await response.json();
        console.log("response:", data);

        if (data.message === "done") {

            document.querySelector(".plate-number").innerHTML =
                data.plate_number || "Not detected";

            filter_image.innerHTML = `
            <img class="block h-full object-cover rounded-2xl"
                 src="http://127.0.0.1:8000/${data.path}?t=${Date.now()}" />

            <div class="absolute bg-gray-300 text-black bottom-[2%] left-[5%] rounded-2xl p-3">
                <p>edge detection</p>
            </div>
        `;
        }

    } catch (err) {
        console.log("ERROR:", err);
    }
}
