# КГ, лабораторная №3 — вариант 5 (сфера), оценка 3

Базовое задание поверх лабораторной №2: одна текстура альбедо (`textures/albedo.bmp`, загрузка через stb_image) вместо сплошного цвета. UV-координаты задаются при построении сферы. Вершины и индексы копируются staging-буфером в память GPU.

Три копии сферы рисуются одним mesh и одним descriptor set: динамический uniform-буфер (свойства каждой модели выбираются сдвигом в `vkCmdBindDescriptorSets`) и одна пара изображение–сэмплер. Push-констант нет. Отдельного выбора текстуры в интерфейсе нет: текстура одна.

Запускать из корня `vulkan-starter-app` (рядом должны лежать `shaders` и `textures`). `C:\cg\CG_lab3` — junction на эту папку: MinGW не собирает проект по пути с «Рабочий стол».

```bat
cd /d C:\cg\CG_lab3\vulkan-starter-app
build-debug\vulkan-starter-app.exe
```

Пересборка:

```bat
cd /d C:\cg\CG_lab3
copy /Y lab3\application.cpp vulkan-starter-app\source\application.cpp
copy /Y lab3\stb_image.h vulkan-starter-app\source\stb_image.h
copy /Y lab3\shader.vert vulkan-starter-app\shaders\shader.vert
copy /Y lab3\shader.frag vulkan-starter-app\shaders\shader.frag
if not exist vulkan-starter-app\textures mkdir vulkan-starter-app\textures
copy /Y lab3\textures\albedo.bmp vulkan-starter-app\textures\albedo.bmp
cmake --build vulkan-starter-app\build-debug --parallel
```
