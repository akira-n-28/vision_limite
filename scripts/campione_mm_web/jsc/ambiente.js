/* DOM finto per eseguire test.js con jsc (JavaScriptCore) fuori dal browser, come revisione_cieca_web/jsc. Prima va
 * caricato un file che definisce ID_PAGINA, gli id di index.html: getElementById restituisce null per gli altri. */
var window = this;
function Elemento(id) {
  this.id = id; this.value = ""; this.checked = false; this.textContent = ""; this.innerHTML = ""; this.className = "";
  this.hidden = false; this.src = ""; this.alt = ""; this.disabled = false; this.style = {}; this.dataset = {};
  this.files = []; this._ascolta = {};
}
Elemento.prototype.addEventListener = function (tipo, fn) { (this._ascolta[tipo] = this._ascolta[tipo] || []).push(fn); };
Elemento.prototype.dispatchEvent = function (evento) {
  var a = (this._ascolta[evento.type] || []).slice();
  for (var i = 0; i < a.length; i++) a[i].call(this, evento);
  return true;
};
Elemento.prototype.click = function () { this.dispatchEvent({type: "click", target: this, preventDefault: function () {}}); };
Elemento.prototype.focus = function () {};
Elemento.prototype.getAttribute = function (k) { return k === "data-famiglia" ? (this.dataset.famiglia || "") : null; };
var ELEMENTI = {};
var document = {
  activeElement: null,
  getElementById: function (id) {
    if (ID_PAGINA.indexOf(id) < 0) return null;
    return ELEMENTI[id] || (ELEMENTI[id] = new Elemento(id));
  },
  addEventListener: function (tipo, fn) { (document._ascolta[tipo] = document._ascolta[tipo] || []).push(fn); },
  _ascolta: {}
};
