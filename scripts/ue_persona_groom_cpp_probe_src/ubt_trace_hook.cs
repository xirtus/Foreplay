using System;
using System.Linq;
using System.Reflection;
using System.Threading;

internal static class StartupHook
{
    private static int _created;

    public static void Initialize()
    {
        AppDomain.CurrentDomain.AssemblyLoad += OnAssemblyLoad;
        try
        {
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                TryCreate(asm);
            }
        }
        catch { }
        var t = new Thread(Poll) { IsBackground = true };
        t.Start();
    }

    private static void OnAssemblyLoad(object sender, AssemblyLoadEventArgs args)
    {
        TryCreate(args.LoadedAssembly);
    }

    private static void Poll()
    {
        for (int i = 0; i < 2400 && Volatile.Read(ref _created) == 0; i++)
        {
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                TryCreate(asm);
                if (Volatile.Read(ref _created) != 0) return;
            }
            Thread.Sleep(25);
        }
    }

    private static void TryCreate(Assembly asm)
    {
        try
        {
            if (asm == null || asm.GetName().Name != "EpicGames.UBA") return;
            var traceType = asm.GetType("EpicGames.UBA.ITrace");
            if (traceType == null) return;
            var globalProp = traceType.GetProperty("GlobalTrace", BindingFlags.Public | BindingFlags.Static);
            if (globalProp != null && globalProp.GetValue(null) != null)
            {
                Interlocked.Exchange(ref _created, 1);
                return;
            }
            var create = traceType.GetMethod("Create", BindingFlags.Public | BindingFlags.Static);
            if (create == null) return;
            System.IO.Directory.CreateDirectory("/tmp/mhpkg_ubt_trace");
            create.Invoke(null, new object[] { "UnrealBuildTool", "/tmp/mhpkg_ubt_trace/Trace.uba", true, "Default" });
            Interlocked.Exchange(ref _created, 1);
        }
        catch
        {
        }
    }
}
