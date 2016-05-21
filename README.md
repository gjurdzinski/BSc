## TODO:
- ~~Trzeba zmienić w słowniku litery na małe -- na chwilę obecną nie znajduje na przykład słowa "albania", bo w korpusie jest z małej, a w polimorfologicu w wielkiej.~~ Słownik "zlowercase'owany"
- ~~Na chwile obecną, jeśli nie znajduje słowa, to przyjmuje je jako formę bazową, a jako tagset pusty string~~ JCh mówi, że to ok


Polimorfologika trzeba sortować w następujący sposób:
```sh
$ LC_ALL=C sort -t";" -k2,2 -o polimorfologik-2.1-lowercase2.txt < polimorfologik-2.1-lowercase.txt
```

Liczba nieznalezionych słów (dla małego testowego korpusu):
- 2177 (7.33%) -- po "zlowercase'owaniu" słownika
- 4514 (15.62%) -- na normalnym słowniku

---
Grzegorz Jurdziński, II UWr
