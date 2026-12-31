using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using Avalonia.Media.Imaging;
using Avalonia.Threading;

namespace TinyAsr.App;

public partial class App : Application
{
    public override void Initialize() => AvaloniaXamlLoader.Load(this);

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            var window = new MainWindow();
            desktop.MainWindow = window;
            if (ScreenshotRequest.Path is { } path)
            {
                window.Opened += (_, _) => DispatcherTimer.RunOnce(() =>
                {
                    try
                    {
                        if (ScreenshotRequest.Demo == "zh")
                            window.ShowDemoText("不要问你的国家能为你做什么，而要问你能为你的国家做什么。", "这是正在识别的文字");
                        else if (ScreenshotRequest.Demo == "en")
                            window.ShowDemoText("Ask not what your country can do for you. Ask what you can do for your country.", "and the live partial");
                        var size = new PixelSize(Math.Max(1, (int)window.Bounds.Width), Math.Max(1, (int)window.Bounds.Height));
                        using var bmp = new RenderTargetBitmap(size, new Vector(96, 96));
                        bmp.Render(window);
                        bmp.Save(path);
                    }
                    finally
                    {
                        desktop.Shutdown();
                    }
                }, TimeSpan.FromSeconds(3));
            }
        }
        base.OnFrameworkInitializationCompleted();
    }
}
