/* DOM finto per eseguire test.js con jsc (JavaScriptCore) fuori dal browser. Prima di questo file va caricato un file
 * che definisce ID_PAGINA, gli id presenti in index.html: getElementById restituisce null per gli altri, come un DOM
 * vero, così un elemento che manca nella pagina fa fallire il test. */
var window = this;

function Elemento(id) {
  this.id = id;
  this.value = "";
  this.checked = false;
  this.textContent = "";
  this.className = "";
  this.hidden = false;
  this.src = "";
  this.alt = "";
  this._ascolta = {};
}
Elemento.prototype.addEventListener = function (tipo, fn) {
  (this._ascolta[tipo] = this._ascolta[tipo] || []).push(fn);
};
Elemento.prototype.removeEventListener = function (tipo, fn) {
  var a = this._ascolta[tipo] || [], i = a.indexOf(fn);
  if (i >= 0) a.splice(i, 1);
};
Elemento.prototype.dispatchEvent = function (evento) {
  var a = (this._ascolta[evento.type] || []).slice();
  for (var i = 0; i < a.length; i++) a[i].call(this, evento);
  return true;
};
Elemento.prototype.click = function () {
  this.dispatchEvent({type: "click", target: this, preventDefault: function () {}});
};
Elemento.prototype.focus = function () {};

function KeyboardEvent(tipo, init) {
  this.type = tipo;
  this.key = init.key;
  this.preventDefault = function () {};
}

var ELEMENTI = {};
var document = {
  getElementById: function (id) {
    if (ID_PAGINA.indexOf(id) < 0) return null;
    return ELEMENTI[id] || (ELEMENTI[id] = new Elemento(id));
  }
};
