// Catálogo de divisas. Agrega o quita denominaciones libremente.
// "lang" = idioma de la voz; "unit"/"unit1" = nombre plural/singular.
window.CATALOG = {
  MXN: { nombre: 'Peso mexicano', lang: 'es-MX', unit: 'pesos', unit1: 'peso',
         billetes: [20, 50, 100, 200, 500, 1000], monedas: [1, 2, 5, 10, 20] },
  USD: { nombre: 'Dólar estadounidense', lang: 'es-MX', unit: 'dólares', unit1: 'dólar',
         billetes: [1, 2, 5, 10, 20, 50, 100], monedas: [0.25, 1] },
  EUR: { nombre: 'Euro', lang: 'es-ES', unit: 'euros', unit1: 'euro',
         billetes: [5, 10, 20, 50, 100, 200, 500], monedas: [1, 2] },
  CAD: { nombre: 'Dólar canadiense', lang: 'es-MX', unit: 'dólares canadienses', unit1: 'dólar canadiense',
         billetes: [5, 10, 20, 50, 100], monedas: [1, 2] },
  GBP: { nombre: 'Libra esterlina', lang: 'es-ES', unit: 'libras', unit1: 'libra',
         billetes: [5, 10, 20, 50], monedas: [1, 2] },
};