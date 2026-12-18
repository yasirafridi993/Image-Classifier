const imageInput=document.querySelector("#imageInput");
const browseButton=document.querySelector("#browseButton");
const editButton=document.querySelector("#editButton");
const removeButton=document.querySelector("#removeButton");
const dropZone=document.querySelector("#dropZone");
const dropEmpty=document.querySelector("#dropEmpty");
const preview=document.querySelector("#preview");
const previewImage=document.querySelector("#previewImage");
const previewName=document.querySelector("#previewName");
const analyzeButton=document.querySelector("#analyzeButton");
const analyzeIcon=document.querySelector("#analyzeIcon");
const analyzeText=document.querySelector("#analyzeText");
const errorMessage=document.querySelector("#errorMessage");
const errorText=document.querySelector("#errorText");
const waitingResult=document.querySelector("#waitingResult");
const classificationResult=document.querySelector("#classificationResult");
const apiStatus=document.querySelector("#apiStatus");
const statusText=document.querySelector("#statusText");
const MAX_IMAGE_BYTES=20*1024*1024;
const API_BASE="";
let selectedFile=null;
let previewUrl=null;

const displayNames={
  abdevilliers:"AB de Villiers",
  babar_azam:"Babar Azam",
  brett_lee:"Brett Lee",
  cristiano_ronaldo:"Cristiano Ronaldo",
  dale_steyn:"Dale Steyn",
  imran_khan:"Imran Khan",
  james_anderson:"James Anderson",
  lional_messi:"Lionel Messi",
  mitchell_starc:"Mitchell Starc",
  m_amir:"Mohammad Amir",
  ricky_ponting:"Ricky Ponting",
  rohit_sharma:"Rohit Sharma",
  shahid_afridi:"Shahid Afridi",
  shoaib_akhtar:"Shoaib Akhtar",
  virat_kholi:"Virat Kohli",
  kholi:"Virat Kohli",
  messi:"Lionel Messi"
};
function displayName(name){ if(displayNames[name]) return displayNames[name]; return name.split("_").filter(Boolean).map(part=>part.charAt(0).toUpperCase()+part.slice(1)).join(" "); }
function setApiStatus(state,label){ apiStatus.className=`status-pill ${state}`; statusText.textContent=label; }
async function checkApi(){
  setApiStatus("connecting","CONNECTING");
  try{
    const response=await fetch(`${API_BASE}/health`,{cache:"no-store"});
    const data=await response.json();
    setApiStatus(response.ok&&data.model_loaded===true?"online":"offline",response.ok&&data.model_loaded===true?"MODEL ONLINE":"SERVER OFFLINE");
  }catch{ setApiStatus("offline","SERVER OFFLINE"); }
}
function showError(message){ errorText.textContent=message; errorMessage.hidden=false; }
function clearError(){ errorText.textContent=""; errorMessage.hidden=true; }
function isSupportedImage(file){
  const supportedTypes=["image/jpeg","image/png","image/webp","image/pjpeg","image/jpg"];
  const supportedExtension=/\.(jpg|jpeg|png|webp|jfif)$/i;
  return supportedTypes.includes(file.type.toLowerCase()) ||
    (!file.type || file.type==="application/octet-stream") && supportedExtension.test(file.name);
}
function selectFile(file){
  clearError();
  if(!file)return;
  if(!isSupportedImage(file)){ showError("Choose a JPG, JPEG, JFIF, PNG or WebP image."); return; }
  if(file.size>MAX_IMAGE_BYTES){ showError("Choose an image smaller than 20 MB."); return; }
  selectedFile=file;
  if(previewUrl)URL.revokeObjectURL(previewUrl);
  previewUrl=URL.createObjectURL(file); previewImage.src=previewUrl; previewName.textContent=file.name;
  dropEmpty.hidden=true; preview.hidden=false; removeButton.hidden=false; analyzeButton.disabled=false;
  waitingResult.hidden=false; classificationResult.hidden=true; classificationResult.innerHTML="";
}
function openFilePicker(){
  imageInput.value="";
  imageInput.click();
}
function clearSelection(){
  selectedFile=null; imageInput.value="";
  if(previewUrl)URL.revokeObjectURL(previewUrl);
  previewUrl=null; previewImage.removeAttribute("src"); preview.hidden=true; dropEmpty.hidden=false;
  removeButton.hidden=true; analyzeButton.disabled=true; clearError();
  waitingResult.hidden=false; classificationResult.hidden=true; classificationResult.innerHTML="";
  setAnalyzeLoading(false);
}
function setAnalyzeLoading(loading){
  analyzeButton.disabled=loading||!selectedFile; analyzeText.textContent=loading?"Analyzing image…":"Analyze image";
  removeButton.disabled=loading; editButton.disabled=loading;
  analyzeIcon.style.display=loading?"none":"block";
}
async function classifyImage(){
  if(!selectedFile)return;
  clearError(); setAnalyzeLoading(true);
  const form=new FormData(); form.append("image",selectedFile,selectedFile.name);
  try{
    const response=await fetch(`${API_BASE}/classify_image`,{method:"POST",body:form});
    const data=await response.json();
    if(!response.ok)throw new Error(data.detail||`The request failed (${response.status}).`);
    if(!Array.isArray(data)||!data.length)throw new Error("The server returned an unexpected result.");
    renderResult(data[0]); setApiStatus("online","MODEL ONLINE");
  }catch(error){ showError(error.message||"Could not classify the image."); setApiStatus("offline","SERVER OFFLINE"); }
  finally{ setAnalyzeLoading(false); }
}
function renderResult(result){
  const name=result.class, probabilities=result.class_probability, dictionary=result.class_dictionary;
  if(typeof name!=="string"||!Array.isArray(probabilities)||!dictionary||typeof dictionary!=="object")throw new Error("The server returned incomplete prediction data.");
  const scores=Object.entries(dictionary).map(([label,index])=>({label,percent:Number(probabilities[index]),winner:label===name}))
    .filter(score=>Number.isFinite(score.percent)).sort((a,b)=>b.percent-a.percent);
  const winner=scores.find(score=>score.winner);
  if(!winner)throw new Error("The server returned an unknown class label.");
  classificationResult.innerHTML=`
    <div class="section-heading"><div class="section-eyebrow">02 / ANALYSIS</div><h2>Your result</h2><p>The model matched this portrait with:</p></div>
    <div class="result-hero"><div class="result-check"><svg viewBox="0 0 24 24"><path d="m9.8 16.5-3.3-3.3-1.4 1.4 4.7 4.7L19.3 9l-1.4-1.4-8.1 8.9ZM12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2Z"/></svg></div>
      <div class="result-name"><strong>${escapeHtml(displayName(winner.label))}</strong><span>SPORTS PERSONALITY</span></div><div class="result-confidence">${winner.percent.toFixed(1)}%</div></div>
    <div class="confidence-title">CLASS CONFIDENCE</div>
    ${scores.map(score=>`<div class="score-row"><div class="score-label ${score.winner?"winner":""}"><span>${escapeHtml(displayName(score.label))}</span><span>${score.percent.toFixed(1)}%</span></div><div class="score-track"><div class="score-bar ${score.winner?"winner":""}" data-width="${Math.max(0,Math.min(100,score.percent))}"></div></div></div>`).join("")}
    <div class="confidence-note">Confidence scores are model estimates, not certainty.</div>`;
  waitingResult.hidden=true; classificationResult.hidden=false;
  requestAnimationFrame(()=>classificationResult.querySelectorAll(".score-bar").forEach(bar=>{bar.style.width=`${bar.dataset.width}%`;}));
}
function escapeHtml(value){const element=document.createElement("span");element.textContent=value;return element.innerHTML;}
browseButton.addEventListener("click",event=>{event.stopPropagation();openFilePicker();});
editButton.addEventListener("click",event=>{event.stopPropagation();openFilePicker();});
removeButton.addEventListener("click",clearSelection);
analyzeButton.addEventListener("click",classifyImage);
dropZone.addEventListener("click",()=>{if(!selectedFile)openFilePicker();});
dropZone.addEventListener("keydown",event=>{if((event.key==="Enter"||event.key===" ")&&!selectedFile){event.preventDefault();openFilePicker();}});
imageInput.addEventListener("change",()=>{
  const file=imageInput.files[0];
  if(file)selectFile(file);
});
["dragenter","dragover"].forEach(type=>dropZone.addEventListener(type,event=>{event.preventDefault();dropZone.classList.add("dragover");}));
["dragleave","drop"].forEach(type=>dropZone.addEventListener(type,event=>{event.preventDefault();dropZone.classList.remove("dragover");}));
dropZone.addEventListener("drop",event=>selectFile(event.dataTransfer.files[0]));
checkApi();
