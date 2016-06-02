# Word embedding for morphologically complex languages

### TODO:
- ~~Jest problem z niepolskimi literami (np. greckie i rosyjskie) - nie ma dla nich form. Trzeba chyba na końcu sprawdzić, czy nie zostały jakieś słowa, dla których nie mamy form.~~ Zrobione
- ~~Trzeba zmienić w słowniku litery na małe -- na chwilę obecną nie znajduje na przykład słowa "albania", bo w korpusie jest z małej, a w polimorfologiku w wielkiej.~~ Słownik "zlowercase'owany"
- ~~Na chwile obecną, jeśli nie znajduje słowa, to przyjmuje je jako formę bazową, a jako tagset pusty string~~ JCh mówi, że to ok
- Przy dużym korpusie w pliku vocab.txt pojawiają się nieprawidłowe znaki utf-8, na czym python się wywala. Na razie nie wiem, jak poradzić sobie z tym inaczej niż usuwając te wiersze. Można je odfiltrować następującym poleceniem:
```sh
$ grep -ax '.*' file > new_file
```


Polimorfologika trzeba sortować w następujący sposób:
```sh
$ LC_ALL=C sort -t";" -k2,2 -o polimorfologik-2.1-lowercase2.txt < polimorfologik-2.1-lowercase.txt
```

Liczba nieznalezionych słów (dla małego testowego korpusu):
- 2177 (7.33%) - po "zlowercase'owaniu" słownika
- 4514 (15.62%) - na normalnym słowniku

---
Grzegorz Jurdziński, II UWr
